"""Robustness evaluation of a fine-tuned OQPF 3D-VLM on ScanQA conditions.

For each degradation condition (``clean`` / ``sparse_50`` / ``hole_cutout``)
the script generates answers on the corresponding offline feature bundles and
reports:

* ``EM@1``   – exact match against any ground-truth answer;
* ``BLEU-4`` – corpus BLEU-4 over word tokens;
* ``w_P_mean`` – mean point-fusion weight. For ``oqpf_gpoe`` this is the
  per-token precision share ``T_P_eff / (T_I + T_P_eff)``; for ``mlp_3d`` it
  degrades to the fraction of tokens that carry a point.

Results are written as a Markdown table (default ``eval_scanqa_robustness.md``).
Per-sample predictions can be dumped with ``--dump_predictions``.

Usage::

    python scripts/eval_scanqa_robustness.py \
        --model_path checkpoints/qav3d-qwen2.5-3b \
        --data_path data/scanqa_qav3d/scanqa_eval.json \
        --point_feat_root data/scanqa_qav3d \
        --image_folder data/scanqa_qav3d \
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

from tinyllava.data.dataset_3d import (  # noqa: E402
    LazySupervised3DDataset,
    load_point_feature_pack,
    parse_grid_size,
)
from tinyllava.model.configuration_tinyllava import TinyLlavaConfig  # noqa: E402
from tinyllava.model.modeling_tinyllava import (  # noqa: E402
    TinyLlavaForConditionalGeneration,
)
from tinyllava.data.template import TemplateFactory  # noqa: E402

CONDITIONS = ("clean", "sparse_50", "hole_cutout")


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
        image_aspect_ratio="square",
        image_processor=getattr(args, "image_processor", None),
        is_multimodal=True,
        conv_version=args.conv_version,
        point_feat_root=args.point_feat_root or str(Path(args.data_path).parent),
        point_condition="clean",
        point_grid_size=args.point_grid_size,
        point_feature_dim=args.point_feature_dim,
    )


def _load_point_fields(dataset, sample):
    path = dataset._resolve_pack_path(sample.get("point_feat_path"))
    if path is None:
        return dataset._placeholder()
    return load_point_feature_pack(path)


def _build_prompt(template, question):
    """Prompt with an empty assistant turn; strip the eager end token."""
    answer_less = template.prompt([question], [""])
    return answer_less.replace("<|im_end|>", "")


def _w_point_mean(aux, token_has_point):
    has = aux.get("has_point", token_has_point)
    has = has.to(torch.bool)
    T_I = aux.get("T_I")
    T_P = aux.get("T_P")
    if T_I is not None and T_P is not None:
        ctx = has.unsqueeze(-1).to(T_P.dtype)
        t_p = T_P * ctx
        w = t_p / (T_I + t_p).clamp_min(1e-8)
        return float(w.mean())
    return float(has.float().mean())


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate_condition(model, tokenizer, template, dataset, args):
    device = args.device
    preds, refs_all, w_points = [], [], []
    prediction_dump = []
    n = min(len(dataset), args.max_samples)
    for i in range(n):
        sample = dataset.list_data_dict[i]
        item = _load_point_fields(dataset, sample)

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

        with torch.no_grad():
            model.encode_images(
                image.unsqueeze(0),
                pt_tokens=item["pt_tokens"].unsqueeze(0).to(device),
                patch_coords=item["patch_coords"].unsqueeze(0).to(device),
                token_mask=item["token_mask"].unsqueeze(0).to(device),
                token_has_point=item["token_has_point"].unsqueeze(0).to(device),
            )
        aux = getattr(model.connector, "last_aux_out", {}) or {}
        w_points.append(_w_point_mean(aux, item["token_has_point"].unsqueeze(0).to(device)))

        prediction_dump.append(
            {"id": sample.get("id", i), "prediction": text, "answers": refs}
        )

    em = sum(exact_match(p, r) for p, r in zip(preds, refs_all))
    row = {
        "condition": args.point_condition,
        "n": len(preds),
        "em": em / max(1, len(preds)),
        "bleu4": corpus_bleu4(preds, refs_all),
        "w_P_mean": sum(w_points) / max(1, len(w_points)),
    }
    return row, prediction_dump


def render_markdown(rows):
    lines = [
        "| Condition | N | EM@1 | BLEU-4 | w_P_mean |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['condition']} | {r['n']} | {r['em']:.3f} | "
            f"{r['bleu4']:.2f} | {r['w_P_mean']:.4f} |"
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
        data_args.point_condition = condition
        dataset = LazySupervised3DDataset(
            data_path=args.data_path, tokenizer=tokenizer, data_args=data_args
        )
        args.point_condition = condition
        row, dump = evaluate_condition(model, tokenizer, template, dataset, args)
        rows.append(row)
        all_predictions[condition] = dump
        print(
            f"[eval] {condition:12s} N={row['n']:4d}  EM@1={row['em']:.3f}  "
            f"BLEU-4={row['bleu4']:.2f}  w_P={row['w_P_mean']:.4f}"
        )

    md = render_markdown(rows)
    with open(args.output_md, "w", encoding="utf-8") as f:
        f.write("# ScanQA Robustness Evaluation\n\n")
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
    p.add_argument("--point_feat_root", default=None)
    p.add_argument("--point_grid_size", default="24,24")
    p.add_argument("--point_feature_dim", type=int, default=1152)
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
    parse_grid_size(args.point_grid_size)  # validate early
    run_eval(args)


if __name__ == "__main__":
    main()