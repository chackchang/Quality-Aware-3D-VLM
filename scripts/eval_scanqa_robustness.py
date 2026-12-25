"""Robustness evaluation of a fine-tuned OCR-context VLM on ScanQA conditions.

For each OCR degradation condition (``clean`` / ``ocr_drop_50`` /
``ocr_corrupt_50`` / ``empty``) the script generates answers on the
corresponding offline OCR feature bundles and reports:

* ``EM@1``       – exact match against any ground-truth answer;
* ``BLEU-4``     – corpus BLEU-4 over word tokens;
* ``w_ocr_mean`` – mean OCR reliability over valid OCR boxes. For ``ocr_context``
  it is the masked mean of ``w_ocr``; for ``mlp_ocr`` it falls back to the raw
  PaddleOCR confidence; ``M=0`` / ``empty`` samples report ``0.0``.

Results are written as a Markdown table (default ``eval_scanqa_robustness.md``).
Per-sample predictions can be dumped with ``--dump_predictions``.

Usage::

    python scripts/eval_scanqa_robustness.py \
        --model_path checkpoints/qav3d-qwen2.5-3b \
        --data_path data/scanqa_ocr/scanqa_eval.json \
        --ocr_feat_root data/scanqa_ocr \
        --image_folder data/scanqa_ocr \
        --output_md eval_results.md
"""

import argparse
import json
import os
import re
import sys
from pathlib import Path

import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tinyllava.data.dataset_ocr import (  # noqa: E402
    LazySupervisedOCRDDataset,
    load_ocr_feature_pack,
)
from tinyllava.model.configuration_tinyllava import TinyLlavaConfig  # noqa: E402
from tinyllava.model.modeling_tinyllava import (  # noqa: E402
    TinyLlavaForConditionalGeneration,
)
from tinyllava.data.template import TemplateFactory  # noqa: E402

CONDITIONS = ("clean", "ocr_drop_50", "ocr_corrupt_50", "empty")

OCR_MODEL_KEYS = ("ocr_embeds", "ocr_boxes", "ocr_conf", "ocr_vis_stats", "ocr_mask")


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _normalize(text):
    text = text.lower().strip()
    text = re.sub(r"[^\w\s]", " ", text)
    return " ".join(text.split())


def exact_match(pred, refs):
    p = _normalize(pred)
    return int(any(p == _normalize(r) for r in refs))


def substring_match(pred, refs):
    """1 if the normalized prediction and any reference contain each other."""
    p = _normalize(pred)
    if not p:
        return 0
    return int(any(
        p in r or r in p
        for r in (_normalize(ref) for ref in refs)
        if r
    ))


def _levenshtein(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(
                prev[j] + 1,
                cur[j - 1] + 1,
                prev[j - 1] + (0 if ca == cb else 1),
            ))
        prev = cur
    return prev[-1]


def anls_score(pred, refs, threshold=0.5):
    """Standard VQA ANLS@threshold against the best-matching reference."""
    p = _normalize(pred)
    best = 0.0
    for ref in refs:
        r = _normalize(ref)
        denom = max(len(p), len(r))
        if denom == 0:
            sim = 1.0
        else:
            sim = 1.0 - _levenshtein(p, r) / denom
        if sim > best:
            best = sim
    return best if best >= threshold else 0.0


def anls_raw(pred, refs):
    """Un-thresholded mean normalized Levenshtein similarity (best ref)."""
    p = _normalize(pred)
    best = 0.0
    for ref in refs:
        r = _normalize(ref)
        denom = max(len(p), len(r))
        sim = 1.0 if denom == 0 else 1.0 - _levenshtein(p, r) / denom
        if sim > best:
            best = sim
    return best


def _ngrams(tokens, n):
    return [tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)]


def corpus_bleu4(preds, refs_list):
    """Corpus BLEU-4 with max reference counts and brevity penalty."""
    if not preds:
        return 0.0
    max_n = 4
    matches = [0] * max_n
    totals = [0] * max_n
    pred_len = 0
    ref_len = 0
    for pred, refs in zip(preds, refs_list):
        ptoks = _normalize(pred).split()
        rtoks = [_normalize(r).split() for r in refs]
        pred_len += len(ptoks)
        if rtoks:
            ref_len += min(
                (abs(len(r) - len(ptoks)), len(r)) for r in rtoks
            )[1]
        for n in range(1, max_n + 1):
            p_counts = {}
            for g in _ngrams(ptoks, n):
                p_counts[g] = p_counts.get(g, 0) + 1
            r_counts = {}
            for rt in rtoks:
                for g in _ngrams(rt, n):
                    r_counts[g] = max(r_counts.get(g, 0), 1)
            for g, c in p_counts.items():
                if g in r_counts:
                    matches[n - 1] += min(c, r_counts[g])
            totals[n - 1] += sum(p_counts.values())
    log_p = 0.0
    for m, t in zip(matches, totals):
        if t == 0 or m == 0:
            return 0.0
        log_p += (1.0 / max_n) * torch.log(torch.tensor(m / t)).item()
    bp = 1.0 if pred_len > ref_len else (
        torch.exp(torch.tensor(1.0 - ref_len / max(pred_len, 1))).item()
    )
    return bp * torch.exp(torch.tensor(log_p)).item()


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def _load_state_dict(model_path):
    bin_path = os.path.join(model_path, "pytorch_model.bin")
    if os.path.isfile(bin_path):
        try:
            return torch.load(bin_path, map_location="cpu", weights_only=True)
        except TypeError:
            return torch.load(bin_path, map_location="cpu")
    safe_path = os.path.join(model_path, "model.safetensors")
    if os.path.isfile(safe_path):
        from safetensors.torch import load_file

        return load_file(safe_path)
    index_path = os.path.join(model_path, "model.safetensors.index.json")
    if os.path.isfile(index_path):
        from safetensors.torch import load_file

        with open(index_path, "r", encoding="utf-8") as f:
            weight_map = json.load(f)["weight_map"]
        state = {}
        for shard in sorted(set(weight_map.values())):
            state.update(load_file(os.path.join(model_path, shard)))
        return state
    raise FileNotFoundError(
        f"no pytorch_model.bin / model.safetensors / sharded safetensors "
        f"under {model_path}"
    )


def load_model_and_tokenizer(model_path, device="cpu", dtype="float32"):
    torch_dtype = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }[dtype]
    config = TinyLlavaConfig.from_pretrained(model_path)
    model = TinyLlavaForConditionalGeneration(config)
    state = _load_state_dict(model_path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(
            f"[eval] load_state_dict: {len(missing)} missing, "
            f"{len(unexpected)} unexpected keys"
        )
    model.to(device=device, dtype=torch_dtype)
    model.eval()
    return model, model.tokenizer


# ---------------------------------------------------------------------------
# Dataset / prompt helpers
# ---------------------------------------------------------------------------

def _build_data_args(args):
    from types import SimpleNamespace

    return SimpleNamespace(
        image_folder=args.image_folder or str(Path(args.data_path).parent),
        image_aspect_ratio=getattr(args, "image_aspect_ratio", "square"),
        image_processor=getattr(args, "image_processor", None),
        is_multimodal=True,
        conv_version=args.conv_version,
        is_ocr=True,
        ocr_feat_root=args.ocr_feat_root or str(Path(args.data_path).parent),
        ocr_condition="clean",
        ocr_embed_dim=getattr(args, "ocr_embed_dim", 2048),
        ocr_vis_stat_dim=getattr(args, "ocr_vis_stat_dim", 2),
    )


def _load_ocr_fields(dataset, i):
    """Return aligned OCR tensors for dataset index ``i``."""
    return dataset.get_ocr_fields(i)


def _build_prompt(template, question):
    """Prompt with an empty assistant turn; strip the eager end token."""
    answer_less = template.prompt([question], [""])
    return answer_less.replace("<|im_end|>", "")


def _ocr_kwargs(ocr_fields, device, dtype=None):
    out = {}
    for key in OCR_MODEL_KEYS:
        value = ocr_fields[key].unsqueeze(0).to(device)
        if dtype is not None and value.is_floating_point():
            value = value.to(dtype=dtype)
        out[key] = value
    return out


def _w_ocr_mean(aux, ocr_mask=None):
    """Masked mean of ``aux['w_ocr']`` over valid OCR boxes."""
    w = aux.get("w_ocr")
    if w is None:
        return 0.0
    mask = aux.get("ocr_mask", ocr_mask)
    if mask is None:
        return float(w.float().mean()) if w.numel() > 0 else 0.0
    mask = mask.to(w.device).to(torch.bool)
    if mask.numel() == 0 or not bool(mask.any()):
        return 0.0
    w = w.detach().float()
    return float((w * mask.to(w.dtype)).sum() / mask.to(w.dtype).sum().clamp_min(1.0))


def _scene_w_ocr_mean(model, image, ocr_fields, device):
    stats = getattr(model, "last_uncertainty_stats", {}) or {}
    if "w_ocr_mean" in stats:
        return float(stats["w_ocr_mean"])
    dtype = next(model.parameters()).dtype
    with torch.no_grad():
        model.encode_images(
            image.unsqueeze(0), **_ocr_kwargs(ocr_fields, device, dtype)
        )
    stats = getattr(model, "last_uncertainty_stats", {}) or {}
    if "w_ocr_mean" in stats:
        return float(stats["w_ocr_mean"])
    aux = getattr(model.connector, "last_aux_out", {}) or {}
    return _w_ocr_mean(aux, ocr_fields["ocr_mask"].unsqueeze(0))


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_condition(model, tokenizer, template, dataset, args):
    device = args.device
    model.eval()
    model_dtype = next(model.parameters()).dtype
    preds, refs_all, w_ocrs = [], [], []
    prediction_dump = []
    n = min(len(dataset), args.max_samples)
    for i in range(n):
        sample = dataset.list_data_dict[i]
        ocr_fields = _load_ocr_fields(dataset, i)
        ocr_kwargs = _ocr_kwargs(ocr_fields, device, model_dtype)

        image = Image.open(
            os.path.join(dataset.data_args.image_folder, sample["image"])
        ).convert("RGB")
        image = dataset.image_preprocess(image).to(device=device, dtype=model_dtype)

        prompt = _build_prompt(template, sample["question"] if "question" in sample
                               else sample["conversations"][0]["value"])
        input_ids = template.tokenizer_image_token(
            prompt, tokenizer, return_tensors="pt"
        ).unsqueeze(0).to(device)

        with torch.no_grad():
            generated = model.generate(
                inputs=input_ids,
                images=image.unsqueeze(0),
                attention_mask=torch.ones_like(input_ids),
                **ocr_kwargs,
                max_new_tokens=args.max_new_tokens,
                do_sample=False,
                num_beams=1,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        if isinstance(generated, (tuple, list)):
            generated = generated[0]
        text = tokenizer.decode(generated[0], skip_special_tokens=True)

        refs = sample.get("answers") or [sample.get("answer", "")]
        preds.append(text)
        refs_all.append(refs)
        w_ocrs.append(_scene_w_ocr_mean(model, image, ocr_fields, device))

        prediction_dump.append(
            {"id": sample.get("id", i), "prediction": text, "answers": refs}
        )

    em = sum(exact_match(p, r) for p, r in zip(preds, refs_all))
    sub = sum(substring_match(p, r) for p, r in zip(preds, refs_all))
    anls = sum(anls_score(p, r) for p, r in zip(preds, refs_all))
    anls_soft = sum(anls_raw(p, r) for p, r in zip(preds, refs_all))
    row = {
        "condition": args.ocr_condition,
        "n": len(preds),
        "em": em / max(1, len(preds)),
        "substring": sub / max(1, len(preds)),
        "anls": anls / max(1, len(preds)),
        "anls_raw": anls_soft / max(1, len(preds)),
        "bleu4": corpus_bleu4(preds, refs_all),
        "w_ocr_mean": sum(w_ocrs) / max(1, len(w_ocrs)),
    }
    return row, prediction_dump


def render_markdown(rows):
    lines = [
        "| Condition | N | EM@1 | Substring | ANLS@0.5 | ANLS_raw | BLEU-4 | w_ocr_mean |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['n']} | {r['em']:.3f} | "
            f"{r['substring']:.3f} | {r['anls']:.3f} | {r['anls_raw']:.3f} | "
            f"{r['bleu4']:.2f} | {r['w_ocr_mean']:.4f} |"
        )
    return "\n".join(lines)


def run_eval(args):
    model, tokenizer = load_model_and_tokenizer(
        args.model_path, args.device, getattr(args, "dtype", "float32")
    )
    if getattr(args, "ocr_embed_dim", None) is None:
        args.ocr_embed_dim = int(getattr(model.config, "ocr_embed_dim", 2048))
    if getattr(args, "ocr_vis_stat_dim", None) is None:
        args.ocr_vis_stat_dim = int(getattr(model.config, "ocr_vis_stat_dim", 2))
    template = TemplateFactory(args.conv_version)()
    data_args = _build_data_args(args)
    data_args.image_processor = data_args.image_processor or getattr(
        model.vision_tower, "_image_processor", None
    )
    if data_args.image_processor is None:
        raise RuntimeError(
            "no image processor available: pass --image_processor_module or use a "
            "checkpoint whose vision tower exposes _image_processor"
        )

    rows = []
    all_predictions = {}
    for condition in args.conditions:
        data_args.ocr_condition = condition
        dataset = LazySupervisedOCRDDataset(
            data_path=args.data_path, tokenizer=tokenizer, data_args=data_args
        )
        args.ocr_condition = condition
        row, dump = evaluate_condition(model, tokenizer, template, dataset, args)
        rows.append(row)
        all_predictions[condition] = dump
        print(
            f"[eval] {condition:16s} N={row['n']:4d}  EM@1={row['em']:.3f}  "
            f"Sub={row['substring']:.3f}  ANLS={row['anls']:.3f}  "
            f"ANLS_raw={row['anls_raw']:.3f}  "
            f"BLEU-4={row['bleu4']:.2f}  w_ocr={row['w_ocr_mean']:.4f}"
        )

    md = render_markdown(rows)
    with open(args.output_md, "w", encoding="utf-8") as f:
        f.write("# ScanQA OCR Robustness Evaluation\n\n")
        f.write(md + "\n")
    print(f"\n{md}\n\n[eval] wrote {args.output_md}")

    if args.dump_predictions:
        with open(args.dump_predictions, "w", encoding="utf-8") as f:
            json.dump(all_predictions, f, indent=2, ensure_ascii=False)
        print(f"[eval] wrote {args.dump_predictions}")
    return rows, all_predictions


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model_path", required=True)
    p.add_argument("--data_path", required=True)
    p.add_argument("--image_folder", default=None)
    p.add_argument("--ocr_feat_root", default=None)
    p.add_argument("--ocr_embed_dim", type=int, default=None)
    p.add_argument("--ocr_vis_stat_dim", type=int, default=None)
    p.add_argument("--image_aspect_ratio", default="square")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--conv_version", default="qwen2_instruct")
    p.add_argument("--max_samples", type=int, default=1000)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--dtype",
        default="float32",
        choices=("float32", "float16", "bfloat16"),
    )
    p.add_argument("--output_md", default="eval_scanqa_robustness.md")
    p.add_argument("--dump_predictions", default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_eval(args)


if __name__ == "__main__":
    main()
