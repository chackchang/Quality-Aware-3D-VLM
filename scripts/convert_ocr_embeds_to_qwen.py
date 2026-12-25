"""Convert existing OCR feature packs from MiniLM to native Qwen embeddings.

The conversion is intentionally offline and does **not** rerun PaddleOCR or
touch the images.  It only replaces ``ocr_embeds`` in the existing
``features/*.pt`` bundles with frozen mean-pooled Qwen ``embed_tokens`` vectors
(2048-d for Qwen2.5-3B) while preserving all other fields and all existing
degradation rules:

* ``clean``            - every OCR box gets its Qwen mean-pooled text vector;
* ``ocr_drop_50``      - the existing dropped-box subset is mapped back to the
                         clean rows by exact box matching and reused;
* ``ocr_corrupt_50``   - rows whose confidence/target were degraded by the
                         existing corruption pass are perturbed with the same
                         relative Gaussian corruption (0.75 * unit Gaussian)
                         and rescaled to their original vector norm;
* ``empty``            - ``M=0`` zero tensors of shape ``[0, D]``.

OCR text lists are read from ``texts``/``ocr_texts`` if present in a source
pack, otherwise from the raw TextVQA JSON (``ocr[].text``) that was used to
build the original feature packs.  No OCR engine is run.

Example::

    python scripts/convert_ocr_embeds_to_qwen.py \
        --src_dir /root/qav3d/data/textvqa_ocr_full \
        --dst_dir /root/qav3d/data/textvqa_ocr_qwen_embed \
        --qwen_model /root/models/Qwen2.5-3B-Instruct \
        --raw_ocr_json /root/qav3d/data/textvqa_raw/textvqa_val_full.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_CONDITIONS = ("clean", "ocr_drop_50", "ocr_corrupt_50", "empty")
CORRUPT_NOISE_SCALE = 0.75


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------

def _load_pack(path: str) -> Dict:
    try:
        pack = torch.load(path, map_location="cpu", weights_only=True)
    except Exception:
        pack = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(pack, dict):
        raise ValueError(f"{path}: expected dict feature pack, got {type(pack).__name__}")
    return pack


def _resolve_path(value, condition: str, root: str) -> str:
    if isinstance(value, dict):
        if condition not in value:
            raise KeyError(
                f"ocr_feat_path has no condition {condition!r}; available: {sorted(value)}"
            )
        value = value[condition]
    if value is None:
        raise KeyError(f"missing ocr_feat_path for condition {condition!r}")
    value = str(value)
    return value if os.path.isabs(value) else os.path.join(root, value)


def _pack_texts(pack: Dict) -> Optional[List[str]]:
    for key in ("texts", "ocr_texts"):
        value = pack.get(key)
        if isinstance(value, (list, tuple)):
            return ["" if v is None else str(v) for v in value]
    return None


def _extract_text_list(value) -> Optional[List[str]]:
    if value is None:
        return None
    if isinstance(value, list):
        out: List[str] = []
        for item in value:
            if isinstance(item, str):
                out.append(item)
            elif isinstance(item, dict):
                text = item.get("text", item.get("ocr_text", item.get("word", "")))
                out.append("" if text is None else str(text))
            else:
                out.append(str(item))
        return out
    if isinstance(value, dict):
        for key in ("texts", "ocr_texts", "ocr", "text"):
            if key in value:
                got = _extract_text_list(value[key])
                if got is not None:
                    return got
    return None


def _extract_records(obj) -> Optional[List[Dict]]:
    if isinstance(obj, list):
        return obj
    if isinstance(obj, dict):
        for key in ("data", "questions", "annotations", "records"):
            value = obj.get(key)
            if isinstance(value, list):
                return value
    return None


def _entry_question(entry: Dict) -> Optional[str]:
    conv = entry.get("conversations")
    if isinstance(conv, list) and conv:
        first = conv[0]
        if isinstance(first, dict):
            text = str(first.get("value", ""))
            # Remove the image placeholder used by prepare_ocr_features.
            for prefix in ("<image>\n", "<image> "):
                if text.startswith(prefix):
                    return text[len(prefix):].strip()
            if text.startswith("<image>"):
                return text[len("<image>"):].strip()
            return text.strip()
    q = entry.get("question") or entry.get("prompt")
    return None if q is None else str(q).strip()


def load_text_lookup(raw_json_path: str, entries: Sequence[Dict]) -> Dict[str, List[str]]:
    """Build ``sample_id -> list[ocr box text]`` from a raw OCR JSON/sidecar."""
    with open(raw_json_path, "r", encoding="utf-8") as f:
        obj = json.load(f)

    sid_map: Dict[str, List[str]] = {}
    pair_map: Dict[Tuple[str, str], List[str]] = {}

    records = _extract_records(obj)
    if records is not None:
        for i, rec in enumerate(records):
            if not isinstance(rec, dict):
                continue
            texts = None
            for key in ("ocr", "ocr_boxes", "texts", "ocr_texts"):
                if key in rec:
                    texts = _extract_text_list(rec[key])
                    if texts is not None:
                        break
            if texts is None:
                continue
            for sid_key in ("sid", "sample_id"):
                if rec.get(sid_key) is not None:
                    sid_map[str(rec[sid_key])] = texts
            scene_id = rec.get("scene_id") or rec.get("scene") or rec.get("id")
            if scene_id is not None:
                sid_map[f"{scene_id}_{i:05d}"] = texts
            image_rel = rec.get("image") or rec.get("image_path")
            question = rec.get("question") or rec.get("prompt")
            if image_rel is not None and question is not None:
                pair_map[(str(image_rel), str(question).strip())] = texts
    elif isinstance(obj, dict):
        # Sidecar keyed by sample id or image/question key.
        for key, value in obj.items():
            texts = _extract_text_list(value)
            if texts is not None:
                sid_map[str(key)] = texts

    resolved: Dict[str, List[str]] = {}
    missing: List[str] = []
    for entry in entries:
        sid = str(entry.get("id"))
        texts = sid_map.get(sid)
        if texts is None:
            image_rel = entry.get("image") or entry.get("image_path")
            question = _entry_question(entry)
            if image_rel is not None and question is not None:
                texts = pair_map.get((str(image_rel), question))
        if texts is None:
            missing.append(sid)
        else:
            resolved[sid] = texts
    if missing:
        sample = ", ".join(missing[:10])
        raise KeyError(
            f"could not resolve OCR texts for {len(missing)} entries from "
            f"{raw_json_path} (e.g. {sample}). Expected raw records with "
            "`ocr[].text` / `ocr_garbage`, or a sidecar keyed by sample id."
        )
    return resolved


# ---------------------------------------------------------------------------
# Frozen Qwen embed_tokens loading + mean pooling
# ---------------------------------------------------------------------------

def _prefer_embed_key(keys: Iterable[str]) -> Optional[str]:
    keys = list(keys)
    for key in keys:
        if key == "model.embed_tokens.weight":
            return key
    for key in keys:
        if key.endswith("embed_tokens.weight"):
            return key
    return None


def load_qwen_embedding_weight(model_path: str) -> torch.Tensor:
    """Load only the frozen Qwen ``embed_tokens.weight`` tensor."""
    # 1) single safetensors file
    single_safe = os.path.join(model_path, "model.safetensors")
    if os.path.isfile(single_safe):
        from safetensors import safe_open

        with safe_open(single_safe, framework="pt", device="cpu") as f:
            key = _prefer_embed_key(f.keys())
            if key is not None:
                return f.get_tensor(key).detach().cpu()

    # 2) sharded safetensors
    safe_index = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(safe_index):
        from safetensors import safe_open

        with open(safe_index, "r", encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        key = _prefer_embed_key(weight_map.keys())
        if key is not None:
            shard = os.path.join(model_path, weight_map[key])
            with safe_open(shard, framework="pt", device="cpu") as f:
                return f.get_tensor(key).detach().cpu()

    # 3) sharded PyTorch bin
    bin_index = os.path.join(model_path, "pytorch_model.bin.index.json")
    if os.path.isfile(bin_index):
        with open(bin_index, "r", encoding="utf-8") as f:
            weight_map = json.load(f).get("weight_map", {})
        key = _prefer_embed_key(weight_map.keys())
        if key is not None:
            shard = os.path.join(model_path, weight_map[key])
            try:
                state = torch.load(shard, map_location="cpu", weights_only=True, mmap=True)
            except TypeError:
                state = torch.load(shard, map_location="cpu", weights_only=True)
            return state[key].detach().cpu()

    # 4) single PyTorch bin
    single_bin = os.path.join(model_path, "pytorch_model.bin")
    if os.path.isfile(single_bin):
        try:
            state = torch.load(single_bin, map_location="cpu", weights_only=True, mmap=True)
        except TypeError:
            state = torch.load(single_bin, map_location="cpu", weights_only=True)
        key = _prefer_embed_key(state.keys())
        if key is not None:
            return state[key].detach().cpu()

    # 5) generic fallback through transformers
    from transformers import AutoModelForCausalLM

    print(f"[convert] selective load unavailable; loading model via transformers: {model_path}")
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    weight = model.get_input_embeddings().weight.detach().cpu().clone()
    del model
    return weight


def _load_tokenizer(model_path: str):
    from transformers import AutoTokenizer

    try:
        return AutoTokenizer.from_pretrained(
            model_path, trust_remote_code=True, use_fast=False
        )
    except Exception:
        return AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)


def encode_texts_qwen_mean_pool(
    texts: Sequence[str],
    tokenizer,
    embed_weight: torch.Tensor,
    device: torch.device,
    batch_size: int = 512,
    storage_dtype: torch.dtype = torch.float32,
) -> Dict[str, torch.Tensor]:
    """Return ``text -> [D]`` mean-pooled Qwen embed_tokens vectors (deterministic)."""
    unique: List[str] = []
    seen = set()
    for text in texts:
        if text not in seen:
            seen.add(text)
            unique.append(text)

    dim = int(embed_weight.shape[1])
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = 0
    pad_id = int(pad_id)

    weight = embed_weight.to(device=device, dtype=torch.float32)
    results: Dict[str, torch.Tensor] = {}
    nonempty = [(i, t) for i, t in enumerate(unique) if t.strip()]
    for i, text in enumerate(unique):
        if not text.strip():
            results[text] = torch.zeros(dim, dtype=storage_dtype)

    for start in range(0, len(nonempty), batch_size):
        chunk = nonempty[start : start + batch_size]
        chunk_texts = [t for _, t in chunk]
        tok = tokenizer(
            chunk_texts,
            add_special_tokens=False,
            padding=False,
            truncation=False,
        )
        id_lists = tok["input_ids"]
        max_len = max((len(ids) for ids in id_lists if len(ids) > 0), default=1)
        ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.bool)
        for row, token_ids in enumerate(id_lists):
            if len(token_ids) == 0:
                continue
            ids[row, : len(token_ids)] = torch.tensor(token_ids, dtype=torch.long)
            mask[row, : len(token_ids)] = True

        with torch.no_grad():
            ids_dev = ids.to(device)
            mask_dev = mask.to(device)
            tok_emb = F.embedding(ids_dev, weight)  # [B, L, D]
            denom = mask_dev.sum(dim=1, keepdim=True).clamp_min(1).to(tok_emb.dtype)
            pooled = (tok_emb * mask_dev.unsqueeze(-1).to(tok_emb.dtype)).sum(dim=1) / denom
            pooled = pooled.detach().to(device="cpu", dtype=storage_dtype)

        for row, (orig_idx, text) in enumerate(chunk):
            if bool(mask[row].any()):
                results[text] = pooled[row]
            else:
                results[text] = torch.zeros(dim, dtype=storage_dtype)
        if (start // batch_size) % 10 == 0:
            print(
                f"[convert] embedded texts {min(start + batch_size, len(nonempty))}"
                f"/{len(nonempty)}"
            )

    del weight
    return {t: results[t] for t in unique}


# ---------------------------------------------------------------------------
# Condition-preserving conversion
# ---------------------------------------------------------------------------

def _stable_seed(*parts, base: int = 0) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).digest()
    return (int.from_bytes(h[:8], "little") + int(base)) % (2**63 - 1)


def _stack_embeddings(
    texts: Sequence[str],
    text_vectors: Dict[str, torch.Tensor],
    storage_dtype: torch.dtype,
) -> torch.Tensor:
    if len(texts) == 0:
        # Caller supplies width; handled separately where needed.
        raise ValueError("empty text list passed to _stack_embeddings")
    return torch.stack([text_vectors[str(t)].to(storage_dtype) for t in texts], dim=0)


def _align_rows_to_clean(
    condition_boxes: torch.Tensor,
    condition_conf: torch.Tensor,
    clean_boxes: torch.Tensor,
    clean_conf: torch.Tensor,
) -> List[int]:
    """Sequentially align a subset pack's rows back to its clean pack rows."""
    if condition_boxes.shape[0] == 0:
        return []
    if condition_boxes.shape == clean_boxes.shape and torch.allclose(
        condition_boxes, clean_boxes, atol=1e-6, rtol=0.0
    ):
        return list(range(clean_boxes.shape[0]))
    keep: List[int] = []
    j = 0
    for r in range(condition_boxes.shape[0]):
        row = condition_boxes[r]
        found = -1
        while j < clean_boxes.shape[0]:
            if torch.allclose(row, clean_boxes[j], atol=1e-6, rtol=0.0):
                found = j
                j += 1
                break
            j += 1
        if found < 0:
            raise ValueError(
                "could not align degraded OCR pack row to clean pack boxes "
                f"(condition row {r}, total clean rows {clean_boxes.shape[0]})"
            )
        keep.append(found)
    return keep


def convert_entry(
    entry: Dict,
    src_dir: str,
    dst_dir: str,
    clean_texts: Sequence[str],
    text_vectors: Dict[str, torch.Tensor],
    embed_dim: int,
    conditions: Sequence[str],
    storage_dtype: torch.dtype,
    seed: int,
) -> Dict[str, int]:
    sid = str(entry["id"])
    feat_paths = entry["ocr_feat_path"]
    src_clean_path = _resolve_path(feat_paths, "clean", src_dir)
    clean_pack = _load_pack(src_clean_path)
    clean_m = int(clean_pack["ocr_embeds"].shape[0])
    if len(clean_texts) != clean_m:
        raise ValueError(
            f"{sid}: raw OCR texts count {len(clean_texts)} != clean pack M {clean_m}; "
            "check --raw_ocr_json alignment"
        )

    if clean_m == 0:
        clean_embeds = torch.zeros((0, embed_dim), dtype=storage_dtype)
    else:
        clean_embeds = _stack_embeddings(clean_texts, text_vectors, storage_dtype)
    if clean_embeds.shape[1] != embed_dim:
        raise ValueError(
            f"{sid}: converted embedding dim {clean_embeds.shape[1]} != {embed_dim}"
        )

    counts: Dict[str, int] = {}
    for condition in conditions:
        src_path = _resolve_path(feat_paths, condition, src_dir)
        out_path = _resolve_path(feat_paths, condition, dst_dir)
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        pack = _load_pack(src_path)
        out = dict(pack)
        m = int(pack["ocr_embeds"].shape[0])
        counts[condition] = m
        if m == 0:
            out["ocr_embeds"] = torch.zeros((0, embed_dim), dtype=storage_dtype)
            torch.save(out, out_path)
            continue

        if condition == "clean":
            new_embeds = clean_embeds
        elif condition == "ocr_drop_50":
            keep = _align_rows_to_clean(
                pack["ocr_boxes_px"], pack.get("ocr_conf"), clean_pack["ocr_boxes_px"],
                clean_pack.get("ocr_conf"),
            )
            new_embeds = clean_embeds[keep]
        elif condition == "ocr_corrupt_50":
            keep = _align_rows_to_clean(
                pack["ocr_boxes_px"], pack.get("ocr_conf"), clean_pack["ocr_boxes_px"],
                clean_pack.get("ocr_conf"),
            )
            base_embeds = clean_embeds[keep].clone()
            # Existing corruption marks corrupted boxes by conf *= 0.2 (and
            # target *= 0.1).  Detect the exact same selection from the saved
            # condition pack rather than relying on a regenerated RNG stream.
            clean_conf = clean_pack["ocr_conf"][keep].float().reshape(-1)
            corr_conf = pack["ocr_conf"].float().reshape(-1)
            changed = ~torch.isclose(corr_conf, clean_conf, atol=1e-6, rtol=0.0)
            for j in range(m):
                if not bool(changed[j]):
                    continue
                gen = torch.Generator().manual_seed(
                    _stable_seed(sid, "ocr_corrupt_50", j, base=seed)
                )
                base = base_embeds[j].float()
                norm = float(base.norm())
                noise = torch.randn(embed_dim, generator=gen, dtype=torch.float32) * CORRUPT_NOISE_SCALE
                if norm > 1e-8:
                    corrupted = F.normalize(base + noise, dim=0) * norm
                else:
                    corrupted = F.normalize(noise, dim=0) * norm
                base_embeds[j] = corrupted.to(storage_dtype)
            new_embeds = base_embeds
        elif condition == "empty":
            # Non-zero source empty pack is unexpected; still emit M=0 embeds
            # while keeping the original condition metadata.
            new_embeds = torch.zeros((0, embed_dim), dtype=storage_dtype)
        else:
            raise ValueError(f"{sid}: unsupported OCR condition {condition!r}")

        out["ocr_embeds"] = new_embeds.contiguous()
        torch.save(out, out_path)
    return counts


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _auto_raw_json(src_dir: str, explicit: Optional[str]) -> Optional[str]:
    candidates: List[str] = []
    if explicit:
        candidates.append(explicit)
    src = Path(src_dir)
    candidates.extend(
        [
            str(src / "ocr_texts.json"),
            str(src / "texts.json"),
            str(src / "raw_ocr.json"),
            str(src / "ocr_records.json"),
            str(src.parent / "textvqa_raw" / "textvqa_val_full.json"),
            str(src.parent / "textvqa_raw" / "textvqa_val_50.json"),
        ]
    )
    for candidate in candidates:
        if candidate and os.path.isfile(candidate):
            return candidate
    return None


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--src_dir", default="data/textvqa_ocr_full")
    p.add_argument("--dst_dir", default="data/textvqa_ocr_qwen_embed")
    p.add_argument("--qwen_model", default="/root/models/Qwen2.5-3B-Instruct")
    p.add_argument(
        "--raw_ocr_json",
        default=None,
        help="Raw TextVQA JSON with `ocr[].text` (or sidecar keyed by sample id). "
        "Auto-detected from sibling data/textvqa_raw/textvqa_val_full.json.",
    )
    p.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS))
    p.add_argument("--batch_size", type=int, default=512)
    p.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    p.add_argument("--storage_dtype", default="float32", choices=("float32", "bfloat16", "float16"))
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="Convert only first N entries (debug).")
    p.add_argument("--no_copy_json", action="store_true")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    t0 = time.time()
    src_dir = os.path.abspath(args.src_dir)
    dst_dir = os.path.abspath(args.dst_dir)
    os.makedirs(dst_dir, exist_ok=True)
    os.makedirs(os.path.join(dst_dir, "features"), exist_ok=True)

    features_json = os.path.join(src_dir, "scanqa_features.json")
    with open(features_json, "r", encoding="utf-8") as f:
        entries = json.load(f)
    if args.limit > 0:
        entries = entries[: args.limit]
    print(f"[convert] src={src_dir} dst={dst_dir} entries={len(entries)}")

    # Resolve raw OCR text lists (prefer texts embedded in source packs when present).
    raw_json = _auto_raw_json(src_dir, args.raw_ocr_json)
    if raw_json is None:
        raise SystemExit(
            "could not find raw OCR JSON; pass --raw_ocr_json pointing to a file "
            "with `ocr[].text` (for example data/textvqa_raw/textvqa_val_full.json)"
        )
    print(f"[convert] raw OCR texts: {raw_json}")
    text_lookup = load_text_lookup(raw_json, entries)

    # Prefer pack-stored texts only if they are present and complete.
    for entry in entries:
        sid = str(entry["id"])
        clean_path = _resolve_path(entry["ocr_feat_path"], "clean", src_dir)
        clean_pack = _load_pack(clean_path)
        pack_texts = _pack_texts(clean_pack)
        if pack_texts is not None:
            if len(pack_texts) != int(clean_pack["ocr_embeds"].shape[0]):
                raise ValueError(f"{sid}: pack texts length mismatch")
            text_lookup[sid] = pack_texts

    all_texts: List[str] = []
    for entry in entries:
        all_texts.extend(text_lookup[str(entry["id"])])
    unique_texts = list(dict.fromkeys(all_texts))
    print(f"[convert] OCR boxes={len(all_texts)} unique texts={len(unique_texts)}")

    # Load frozen Qwen tokenizer + embed_tokens.
    print(f"[convert] loading Qwen tokenizer/embed_tokens from {args.qwen_model}")
    tokenizer = _load_tokenizer(args.qwen_model)
    embed_weight = load_qwen_embedding_weight(args.qwen_model)
    if embed_weight.dim() != 2:
        raise ValueError(f"unexpected embed_tokens shape {tuple(embed_weight.shape)}")
    embed_dim = int(embed_weight.shape[1])
    if embed_dim != 2048:
        print(f"[convert] warning: embed_tokens dim is {embed_dim}, expected 2048 for Qwen2.5-3B")
    device_str = args.device
    if device_str == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    print(
        f"[convert] embed_tokens weight={tuple(embed_weight.shape)} "
        f"device={device} storage_dtype={args.storage_dtype}"
    )
    storage_dtype = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }[args.storage_dtype]
    text_vectors = encode_texts_qwen_mean_pool(
        unique_texts,
        tokenizer,
        embed_weight,
        device=device,
        batch_size=args.batch_size,
        storage_dtype=storage_dtype,
    )
    del embed_weight, tokenizer

    totals = {c: 0 for c in args.conditions}
    processed = 0
    for idx, entry in enumerate(entries):
        sid = str(entry["id"])
        counts = convert_entry(
            entry,
            src_dir=src_dir,
            dst_dir=dst_dir,
            clean_texts=text_lookup[sid],
            text_vectors=text_vectors,
            embed_dim=embed_dim,
            conditions=args.conditions,
            storage_dtype=storage_dtype,
            seed=args.seed,
        )
        for c, m in counts.items():
            totals[c] = totals.get(c, 0) + m
        processed += 1
        if processed % 250 == 0 or processed == len(entries):
            print(
                f"[convert] {processed}/{len(entries)} entries "
                f"({time.time() - t0:.1f}s)"
            )

    if not args.no_copy_json:
        for fname in os.listdir(src_dir):
            if not fname.endswith(".json") or fname in ("meta.json", "validation_report.json"):
                continue
            src_path = os.path.join(src_dir, fname)
            if os.path.isfile(src_path):
                shutil.copy2(src_path, os.path.join(dst_dir, fname))

    src_meta = {}
    src_meta_path = os.path.join(src_dir, "meta.json")
    if os.path.isfile(src_meta_path):
        with open(src_meta_path, "r", encoding="utf-8") as f:
            src_meta = json.load(f)
    meta = dict(src_meta)
    meta.update(
        {
            "conditions": list(args.conditions),
            "ocr_embed_dim": embed_dim,
            "ocr_embed_model": args.qwen_model,
            "ocr_embed_backend": "qwen_embed_tokens_mean_pool",
            "source_dir": src_dir,
            "raw_ocr_json": raw_json,
            "summary": {
                "entries": processed,
                "boxes_per_condition": totals,
                "embed_dim": embed_dim,
                "elapsed_sec": round(time.time() - t0, 2),
            },
        }
    )
    with open(os.path.join(dst_dir, "meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
