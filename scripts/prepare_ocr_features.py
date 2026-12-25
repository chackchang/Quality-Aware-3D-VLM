"""Offline OCR region feature preparation for the OCR context connector.

For every ScanQA-style sample this script produces one ``.pt`` feature bundle
per OCR condition (``clean`` / ``ocr_drop_50`` / ``ocr_corrupt_50`` /
``empty``):

* ``ocr_embeds``          – frozen MiniLM sentence embedding of each OCR text
  (384-d, L2-normalized);
* ``ocr_boxes_px``        – original-image pixel ``xyxy`` boxes (transformed to
  the CLIP canvas at dataset load time for exact alignment);
* ``ocr_conf``            – raw PaddleOCR confidence;
* ``ocr_vis_stats``       – ``[h_norm, lap_norm]`` effective pixel height and
  local Laplacian variance on the CLIP canvas;
* ``ocr_quality_target``  – ``s_ocr = 1 - CER`` against OCR ground truth;
* ``ocr_visibility_target``(stored as ``ocr_vis_target``) – self-supervised
  ``s_vis`` from the visual stats, supervising ``w_vis``;
* ``ocr_transform_meta``  – aspect/canvas metadata validated by the dataset.

Two modes
---------
Dummy mode (no downloads / no OCR engine required)::

    python scripts/prepare_ocr_features.py --dummy_mode \
        --output_dir data/scanqa_ocr_dummy --dummy_train_samples 10 \
        --dummy_eval_samples 4 --dummy_image_size 32 --img_size 32 \
        --ocr_embed_dim 384

Real mode expects a ScanQA JSON whose records optionally carry an ``"ocr"``
list (or a sidecar ``--ocr_json`` keyed by image/id/scene)::

    {
      "question": "...", "answers": ["..."], "image": "frames/0.jpg",
      "ocr": [
        {"text": "chair", "box": [x1, y1, x2, y2], "confidence": 0.93,
         "gt_text": "chair"}
      ]
    }

``box`` is in original-image pixels; ``gt_text`` is optional (boxes without it
keep ``ocr_quality_mask=False`` and are excluded from ``L_quality``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence, Tuple

import torch
from PIL import Image, ImageOps

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from oqpf.ocr_features import (  # noqa: E402
    OCR_CONDITIONS,
    boxes_to_canvas,
    build_canvas_image,
    local_visual_stats,
)

CONDITIONS = OCR_CONDITIONS
_SENTENCE_MODEL_CACHE: Dict[str, object] = {}
_EMBED_CACHE: Dict[str, torch.Tensor] = {}


# ---------------------------------------------------------------------------
# Text / CER helpers
# ---------------------------------------------------------------------------

def edit_distance(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost))
        prev = cur
    return prev[-1]


def char_error_rate(pred: str, ref: str) -> float:
    """Character error rate clipped to ``[0, 1]``."""
    pred = "" if pred is None else str(pred)
    ref = "" if ref is None else str(ref)
    if len(ref) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    rate = edit_distance(pred, ref) / float(len(ref))
    return float(min(1.0, max(0.0, rate)))


def _encode_embeddings(
    texts: Sequence[str],
    model_name: str,
    embed_dim: int,
    dummy: bool,
    seed: int,
) -> torch.Tensor:
    if len(texts) == 0:
        return torch.zeros((0, embed_dim), dtype=torch.float32)
    if dummy:
        out = torch.zeros((len(texts), embed_dim), dtype=torch.float32)
        for i, text in enumerate(texts):
            # Deterministic text-conditioned pseudo embedding for offline tests.
            h = abs(hash((text, seed + i))) % (2**31 - 1)
            g = torch.Generator().manual_seed(h)
            out[i] = torch.randn(embed_dim, generator=g)
        return torch.nn.functional.normalize(out, dim=-1)
    try:
        from sentence_transformers import SentenceTransformer
    except Exception as exc:  # pragma: no cover - depends on environment
        raise RuntimeError(
            "real OCR feature preparation needs `sentence-transformers` for the "
            "frozen MiniLM encoder (pip install sentence-transformers), or pass "
            "--dummy_mode for the offline fixture"
        ) from exc
    model = _SENTENCE_MODEL_CACHE.get(model_name)
    if model is None:
        model = SentenceTransformer(model_name)
        _SENTENCE_MODEL_CACHE[model_name] = model

    missing: List[str] = []
    seen = set()
    for text in texts:
        if text not in _EMBED_CACHE and text not in seen:
            missing.append(text)
            seen.add(text)
    if missing:
        new_emb = model.encode(
            missing, normalize_embeddings=True, convert_to_tensor=True,
            show_progress_bar=False,
        ).detach().cpu().float()
        for text, vec in zip(missing, new_emb):
            _EMBED_CACHE[text] = vec
    emb = torch.stack([_EMBED_CACHE[t] for t in texts], dim=0)
    if emb.shape[1] != embed_dim:
        raise ValueError(
            f"OCR embedding model produced dim {emb.shape[1]} but "
            f"--ocr_embed_dim={embed_dim}"
        )
    return emb


# ---------------------------------------------------------------------------
# Pack construction
# ---------------------------------------------------------------------------

def _processor_from_args(args) -> SimpleNamespace:
    if args.dummy_mode:
        size = int(args.img_size)
        return SimpleNamespace(
            size={"height": size, "width": size},
            crop_size={"height": size, "width": size},
            do_center_crop=False,
            image_mean=[0.5, 0.5, 0.5],
        )
    size = int(args.img_size)
    return SimpleNamespace(
        size={"shortest_edge": size},
        crop_size={"height": size, "width": size},
        do_center_crop=True,
        image_mean=[0.48145466, 0.4578275, 0.40821073],
    )


def _normalize_ocr_items(items: Sequence[Dict]) -> List[Dict]:
    out = []
    for item in items or []:
        text = item.get("text", item.get("ocr_text", ""))
        box = item.get("box", item.get("bbox"))
        if box is None:
            raise KeyError(f"OCR item missing box/bbox: {item}")
        conf = item.get("confidence", item.get("conf", 1.0))
        gt_text = item.get("gt_text", item.get("ground_truth", None))
        out.append(
            {
                "text": str(text),
                "box": [float(v) for v in box[:4]],
                "confidence": float(conf),
                "gt_text": None if gt_text is None else str(gt_text),
            }
        )
    return out


def _empty_pack(img_size: torch.Tensor, meta: Dict, embed_dim: int,
                vis_dim: int = 2) -> Dict:
    return {
        "ocr_embeds": torch.zeros((0, embed_dim), dtype=torch.float32),
        "ocr_boxes_px": torch.zeros((0, 4), dtype=torch.float32),
        "ocr_img_size": img_size.to(torch.long),
        "ocr_conf": torch.zeros((0, 1), dtype=torch.float32),
        "ocr_vis_stats": torch.zeros((0, vis_dim), dtype=torch.float32),
        "ocr_quality_target": torch.zeros((0, 1), dtype=torch.float32),
        "ocr_quality_mask": torch.zeros((0,), dtype=torch.bool),
        "ocr_vis_target": torch.zeros((0, 1), dtype=torch.float32),
        "ocr_transform_meta": dict(meta),
    }


def build_base_features(
    image_path: str,
    ocr_items: Sequence[Dict],
    processor,
    aspect_ratio: str,
    embed_model: str,
    embed_dim: int,
    dummy: bool,
    seed: int,
) -> Dict:
    """Compute condition-independent OCR / visual features for one image."""
    image = Image.open(image_path)
    try:
        image = ImageOps.exif_transpose(image)
    except Exception:
        pass
    image = image.convert("RGB")
    canvas_img, geom = build_canvas_image(image, processor, aspect_ratio)
    canvas_h = int(round(geom["canvas_h"]))
    canvas_w = int(round(geom["canvas_w"]))
    meta = {
        "aspect_ratio": aspect_ratio,
        "canvas_h": canvas_h,
        "canvas_w": canvas_w,
    }
    img_size = torch.tensor([image.height, image.width], dtype=torch.long)
    items = _normalize_ocr_items(ocr_items)
    m = len(items)
    if m == 0:
        return _empty_pack(img_size, meta, embed_dim)

    boxes_px = torch.tensor([it["box"] for it in items], dtype=torch.float32)
    boxes_norm, valid = boxes_to_canvas(
        boxes_px, image.size, processor, aspect_ratio
    )
    vis_stats, vis_target = local_visual_stats(canvas_img, boxes_norm, valid)
    if vis_stats.shape[1] != 2:
        raise RuntimeError("local_visual_stats must return 2 channels")

    texts = [it["text"] for it in items]
    embeds = _encode_embeddings(texts, embed_model, embed_dim, dummy, seed)
    conf = torch.tensor(
        [[min(1.0, max(0.0, it["confidence"]))] for it in items],
        dtype=torch.float32,
    )
    quality_target = torch.zeros((m, 1), dtype=torch.float32)
    quality_mask = torch.zeros((m,), dtype=torch.bool)
    for j, it in enumerate(items):
        if it["gt_text"] is not None:
            quality_target[j, 0] = 1.0 - char_error_rate(it["text"], it["gt_text"])
            quality_mask[j] = True

    return {
        "ocr_embeds": embeds,
        "ocr_boxes_px": boxes_px,
        "ocr_img_size": img_size,
        "ocr_conf": conf,
        "ocr_vis_stats": vis_stats,
        "ocr_quality_target": quality_target,
        "ocr_quality_mask": quality_mask,
        "ocr_vis_target": vis_target,
        "ocr_transform_meta": meta,
    }


def _subset_pack(pack: Dict, keep: torch.Tensor) -> Dict:
    out = dict(pack)
    for key in (
        "ocr_embeds",
        "ocr_boxes_px",
        "ocr_conf",
        "ocr_vis_stats",
        "ocr_quality_target",
        "ocr_quality_mask",
        "ocr_vis_target",
    ):
        out[key] = pack[key][keep]
    return out


def make_condition_pack(base: Dict, condition: str, seed: int) -> Dict:
    m = int(base["ocr_embeds"].shape[0])
    if condition == "clean":
        return base
    if condition == "empty":
        embed_dim = base["ocr_embeds"].shape[1]
        return _empty_pack(base["ocr_img_size"], base["ocr_transform_meta"], embed_dim)
    if condition == "ocr_drop_50":
        if m == 0:
            return base
        g = torch.Generator().manual_seed(seed)
        keep = torch.rand((m,), generator=g) < 0.5
        return _subset_pack(base, keep)
    if condition == "ocr_corrupt_50":
        if m == 0:
            return base
        g = torch.Generator().manual_seed(seed)
        corrupt = torch.rand((m,), generator=g) < 0.5
        out = dict(base)
        embeds = base["ocr_embeds"].clone()
        conf = base["ocr_conf"].clone()
        q_target = base["ocr_quality_target"].clone()
        for j in range(m):
            if bool(corrupt[j]):
                noise = torch.randn(embeds.shape[1], generator=g)
                embeds[j] = torch.nn.functional.normalize(
                    embeds[j] + 0.75 * noise, dim=0
                )
                conf[j] = conf[j] * 0.2
                q_target[j] = q_target[j] * 0.1
        out["ocr_embeds"] = embeds
        out["ocr_conf"] = conf
        out["ocr_quality_target"] = q_target
        return out
    raise ValueError(f"unknown condition {condition!r}")


def write_features(
    sid: str,
    image_path: str,
    ocr_items: Sequence[Dict],
    out_features_dir: str,
    processor,
    aspect_ratio: str,
    embed_model: str,
    embed_dim: int,
    conditions: Sequence[str],
    dummy: bool,
    seed: int = 0,
) -> Dict[str, str]:
    base = build_base_features(
        image_path, ocr_items, processor, aspect_ratio,
        embed_model, embed_dim, dummy, seed,
    )
    paths = {}
    for ci, cond in enumerate(conditions):
        pack = make_condition_pack(base, cond, seed=seed + 1009 * (ci + 1))
        path = os.path.join(out_features_dir, f"{sid}_{cond}.pt")
        torch.save(pack, path)
        rel = os.path.relpath(path, os.path.dirname(out_features_dir))
        paths[cond] = rel.replace(os.sep, "/")
    return paths


def to_entry(sid: str, image_rel: str, question: str, answers: Sequence[str],
             feat_paths: Dict[str, str]) -> Dict:
    answer = answers[0] if answers else ""
    return {
        "id": sid,
        "image": image_rel,
        "conversations": [
            {"from": "human", "value": "<image>\n" + question},
            {"from": "gpt", "value": answer},
        ],
        "answers": list(answers),
        "ocr_feat_path": feat_paths,
    }


# ---------------------------------------------------------------------------
# Dummy mode
# ---------------------------------------------------------------------------

OBJECTS = ("chair", "table", "sofa", "bed", "door", "cabinet")
COLORS = ("gray", "brown", "black", "white")
DUMMY_M_PATTERN = (3, 0, 2, 1)


def synth_qa(i: int) -> Tuple[str, List[str]]:
    obj = OBJECTS[i % len(OBJECTS)]
    color = COLORS[(i // len(OBJECTS)) % len(COLORS)]
    question = f"What color is the {obj}?"
    answers = [color, f"the {obj} is {color}", color]
    return question, answers


def make_dummy_image(path: str, size: int, seed: int):
    g = torch.Generator().manual_seed(seed)
    # Smooth random gradient + shapes so Laplacian variance is non-degenerate.
    yy, xx = torch.meshgrid(
        torch.linspace(0.0, 1.0, size), torch.linspace(0.0, 1.0, size), indexing="ij"
    )
    base = torch.rand(3, generator=g)
    img = (
        base[:, None, None]
        * (0.5 + 0.5 * torch.stack([xx, yy, (xx + yy) * 0.5], dim=0))
        * 255.0
    )
    noise = torch.randn((3, size, size), generator=g) * 12.0
    arr = (img + noise).clamp(0, 255).to(torch.uint8).permute(1, 2, 0).numpy()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.fromarray(arr).save(path, quality=95)


def make_dummy_ocr_items(i: int, image_size: int) -> List[Dict]:
    m = DUMMY_M_PATTERN[i % len(DUMMY_M_PATTERN)]
    if m == 0:
        return []
    g = torch.Generator().manual_seed(1000 + i)
    items = []
    for j in range(m):
        x1 = 0.05 + 0.25 * j + 0.03 * float(torch.rand(1, generator=g))
        y1 = 0.08 + 0.10 * j + 0.03 * float(torch.rand(1, generator=g))
        w = 0.18 + 0.05 * float(torch.rand(1, generator=g))
        h = 0.10 + 0.06 * float(torch.rand(1, generator=g))
        x2 = min(0.98, x1 + w)
        y2 = min(0.98, y1 + h)
        text = OBJECTS[(i + j) % len(OBJECTS)]
        # Every third box has no ground truth -> excluded from L_quality.
        if (i + j) % 3 == 2:
            gt_text = None
        elif (i + j) % 4 == 1:
            gt_text = text[:-1] + "x"
        else:
            gt_text = text
        conf = 0.35 + 0.60 * float(torch.rand(1, generator=g))
        items.append(
            {
                "text": text,
                "box": [
                    x1 * image_size, y1 * image_size,
                    x2 * image_size, y2 * image_size,
                ],
                "confidence": conf,
                "gt_text": gt_text,
            }
        )
    return items


def run_dummy(args, processor) -> Dict[str, int]:
    out = Path(args.output_dir)
    feat_dir = out / "features"
    img_dir = out / "images"
    feat_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    splits = {"train": args.dummy_train_samples, "eval": args.dummy_eval_samples}
    counts = {}
    for split, n in splits.items():
        entries = []
        for i in range(n):
            sid = f"{split}_{i:04d}"
            question, answers = synth_qa(i)
            img_path = str(img_dir / f"{sid}.jpg")
            make_dummy_image(img_path, args.dummy_image_size, args.seed + i)
            items = make_dummy_ocr_items(i, args.dummy_image_size)
            paths = write_features(
                sid, img_path, items, str(feat_dir), processor,
                args.image_aspect_ratio, args.ocr_embed_model,
                args.ocr_embed_dim, args.conditions, dummy=True,
                seed=args.seed + i,
            )
            entries.append(
                to_entry(sid, f"images/{sid}.jpg", question, answers, paths)
            )
        path = out / f"scanqa_{split}.json"
        with open(path, "w", encoding="utf-8") as f:
            json.dump(entries, f, indent=2, ensure_ascii=False)
        counts[split] = len(entries)
    return counts


# ---------------------------------------------------------------------------
# Real mode
# ---------------------------------------------------------------------------

def _resolve_ocr_items(rec: Dict, ocr_sidecar: Dict, image_rel: str) -> List[Dict]:
    if rec.get("ocr") is not None:
        return rec["ocr"]
    if rec.get("ocr_boxes") is not None:
        return rec["ocr_boxes"]
    for key in (image_rel, rec.get("image"), rec.get("id"), rec.get("scene_id")):
        if key is not None and str(key) in ocr_sidecar:
            return ocr_sidecar[str(key)]
    return []


def run_real(args, processor) -> Dict[str, int]:
    out = Path(args.output_dir)
    feat_dir = out / "features"
    feat_dir.mkdir(parents=True, exist_ok=True)
    with open(args.scanqa_json, "r", encoding="utf-8") as f:
        records = json.load(f)
    if isinstance(records, dict):
        records = records.get("data", records.get("questions", []))
    ocr_sidecar = {}
    if args.ocr_json:
        with open(args.ocr_json, "r", encoding="utf-8") as f:
            ocr_sidecar = json.load(f)

    image_root = args.image_folder or os.path.dirname(args.scanqa_json)
    entries = []
    for i, rec in enumerate(records):
        scene_id = rec.get("scene_id") or rec.get("scene") or rec.get("id")
        if scene_id is None:
            raise KeyError(f"record {i} has no scene_id")
        question = rec.get("question") or rec.get("prompt")
        answers = rec.get("answers")
        if answers is None:
            single = rec.get("answer")
            answers = [single] if isinstance(single, str) else list(single or [])
        if not question or not answers:
            raise KeyError(f"record {i}: missing question or answers")
        sid = f"{scene_id}_{i:05d}"
        image_rel = rec.get("image") or rec.get("image_path")
        if image_rel is None:
            raise KeyError(f"record {i}: missing image path")
        image_path = (
            image_rel if os.path.isabs(image_rel)
            else os.path.join(image_root, image_rel)
        )
        items = _resolve_ocr_items(rec, ocr_sidecar, image_rel)
        paths = write_features(
            sid, image_path, items, str(feat_dir), processor,
            args.image_aspect_ratio, args.ocr_embed_model,
            args.ocr_embed_dim, args.conditions, dummy=False,
            seed=args.seed + i,
        )
        entries.append(to_entry(sid, image_rel, question, answers, paths))

    path = out / (args.output_json or "scanqa_features.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(entries, f, indent=2, ensure_ascii=False)
    return {"entries": len(entries)}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--dummy_mode", action="store_true")
    p.add_argument("--dummy_train_samples", type=int, default=10)
    p.add_argument("--dummy_eval_samples", type=int, default=4)
    p.add_argument("--dummy_image_size", type=int, default=32)

    p.add_argument("--scanqa_json", default=None)
    p.add_argument("--ocr_json", default=None,
                   help="Optional sidecar OCR JSON keyed by image/id/scene.")
    p.add_argument("--image_folder", default=None)
    p.add_argument("--output_json", default=None)

    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--ocr_embed_model", default="sentence-transformers/all-MiniLM-L6-v2")
    p.add_argument("--ocr_embed_dim", type=int, default=384)
    p.add_argument("--img_size", type=int, default=336)
    p.add_argument("--image_aspect_ratio", default="square",
                   choices=["square", "pad", "anyres"])
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.image_aspect_ratio == "anyres":
        raise NotImplementedError(
            "image_aspect_ratio='anyres' is not supported by the OCR context adapter"
        )
    if not args.dummy_mode:
        missing = [k for k in ("scanqa_json",) if getattr(args, k) is None]
        if missing:
            raise SystemExit(f"real mode needs --{missing[0]} (or pass --dummy_mode)")
    for cond in args.conditions:
        if cond not in CONDITIONS:
            raise ValueError(f"unknown OCR condition {cond!r}; expected {CONDITIONS}")
    torch.manual_seed(args.seed)
    processor = _processor_from_args(args)
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if args.dummy_mode:
        summary = run_dummy(args, processor)
    else:
        summary = run_real(args, processor)

    meta = {
        "conditions": list(args.conditions),
        "img_size": int(args.img_size),
        "image_aspect_ratio": args.image_aspect_ratio,
        "ocr_embed_dim": int(args.ocr_embed_dim),
        "ocr_embed_model": args.ocr_embed_model,
        "summary": summary,
    }
    with open(out / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
