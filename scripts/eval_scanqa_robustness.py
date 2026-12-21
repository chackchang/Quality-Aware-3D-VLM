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
    raise FileNotFoundError(
        f"no pytorch_model.bin or model.safetensors under {model_path}"
    )


def load_model_and_tokenizer(model_path, device="cpu"):
    config = TinyLlavaConfig.from_pretrained(model_path)
    model = TinyLlavaForConditionalGeneration(config)
    state = _load_state_dict(model_path)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(
            f"[eval] load_state_dict: {len(missing)} missing, "
            f"{len(unexpected)} unexpected keys"
        )
    model.to(device)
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
        ocr_embed_dim=getattr(args, "ocr_embed_dim", 384),
        ocr_vis_stat_dim=getattr(args, "ocr_vis_stat_dim", 2),
    )


def _load_ocr_fields(dataset, i):
    """Return aligned OCR tensors for dataset index ``i``."""
    return dataset.get_ocr_fields(i)


def _build_prompt(template, question):
    """Prompt with an empty assistant turn; strip the eager end token."""
    answer_less = template.prompt([question], [""])
    return answer_less.replace("<|im_end|>", "")


def _ocr_kwargs(ocr_fields, device):
    return {
        key: ocr_fields[key].unsqueeze(0).to(device)
        for key in OCR_MODEL_KEYS
    }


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
    with torch.no_grad():
        model.encode_images(image.unsqueeze(0), **_ocr_kwargs(ocr_fields, device))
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
    preds, refs_all, w_ocrs = [], [], []
    prediction_dump = []
    n = min(len(dataset), args.max_samples)
    for i in range(n):
        sample = dataset.list_data_dict[i]
        ocr_fields = _load_ocr_fields(dataset, i)
        ocr_kwargs = _ocr_kwargs(ocr_fields, device)

        image = Image.open(
            os.path.join(dataset.data_args.image_folder, sample["image"])
        ).convert("RGB")
        image = dataset.image_preprocess(image).to(device)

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
    row = {
        "condition": args.ocr_condition,
        "n": len(preds),
        "em": em / max(1, len(preds)),
        "bleu4": corpus_bleu4(preds, refs_all),
        "w_ocr_mean": sum(w_ocrs) / max(1, len(w_ocrs)),
    }
    return row, prediction_dump


def render_markdown(rows):
    lines = [
        "| Condition | N | EM@1 | BLEU-4 | w_ocr_mean |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['n']} | {r['em']:.3f} | "
            f"{r['bleu4']:.2f} | {r['w_ocr_mean']:.4f} |"
        )
    return "\n".join(lines)


def run_eval(args):
    model, tokenizer = load_model_and_tokenizer(args.model_path, args.device)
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
    p.add_argument("--ocr_embed_dim", type=int, default=384)
    p.add_argument("--ocr_vis_stat_dim", type=int, default=2)
    p.add_argument("--image_aspect_ratio", default="square")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--conv_version", default="qwen2_instruct")
    p.add_argument("--max_samples", type=int, default=1000)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_md", default="eval_scanqa_robustness.md")
    p.add_argument("--dump_predictions", default=None)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    run_eval(args)


if __name__ == "__main__":
    main()
