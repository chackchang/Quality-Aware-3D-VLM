"""AI-Infra serving benchmark and the two paper-ready Markdown tables.

Two independent outputs are produced:

**Table 1 – algorithm / safety robustness.**  ``EM@1``, ``BLEU-4``,
``w_ocr_mean`` and a *Hallucination Rate* for three model variants
(``MLP-OCR (SFT)``, ``OCR-Context (SFT)``, ``OCR-Context (SFT + UG-GRPO)``) on
the ``clean / ocr_drop_50 / ocr_corrupt_50 / empty`` conditions.

**Table 2 – inference performance.**  ``TTFT`` (ms), ``P50/P99`` end-to-end
latency (ms), throughput (tokens/s), peak VRAM and KV-cache (GB) at batch sizes
``1 / 4 / 8`` for:

* ``HF Native (576+M tokens)`` – full multimodal sequence;
* ``Dynamic OCR Token Pruning`` – ``prune_ocr_tokens=True``: all 576 RGB tokens
  are kept and OCR tokens with ``w_ocr < 0.3`` are dropped (all OCR tokens may
  be dropped);
* ``vLLM Engine`` when ``vllm`` imports, otherwise an explicitly labelled
  PyTorch fallback.

Honesty notes
-------------
* On CPU (or without CUDA) peak VRAM is reported as ``N/A (CPU)``; the
  KV-cache column is an analytical *estimate* from the LM config and is marked
  ``(est.)``. Nothing is fabricated.
* The custom :class:`TinyLlavaForConditionalGeneration` is not a stock HF
  architecture, so a real vLLM engine needs a multimodal plugin. If ``vllm`` is
  importable but cannot serve this model, the row is labelled as a PyTorch
  fallback – it is never presented as a vLLM measurement.

Usage::

    python scripts/benchmark_serving.py \
        --model_path checkpoints/qav3d-qwen2.5-3b-sft \
        --baseline_model_path checkpoints/qav3d-qwen2.5-3b-mlp \
        --grpo_model_path checkpoints/qav3d-qwen2.5-3b-uggrpo \
        --data_path data/scanqa_ocr/scanqa_eval.json \
        --image_folder data/scanqa_ocr \
        --ocr_feat_root data/scanqa_ocr \
        --conditions clean ocr_drop_50 ocr_corrupt_50 empty \
        --batch_sizes 1 4 8 --num_trials 20 --max_new_tokens 32 \
        --output_md benchmark_serving.md
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Sequence

import torch

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
for _p in (str(HERE), str(PROJECT_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# Stub optional training deps before importing tinyllava (mirrors the fixture).
from train_grpo import _ensure_optional_deps, is_abstention, normalize_text  # noqa: E402

_ensure_optional_deps()

from tinyllava.data.dataset_ocr import (  # noqa: E402
    LazySupervisedOCRDDataset,
    load_ocr_feature_pack,
)

# Reuse the robustness-eval metric implementations and prompt builder.
from eval_scanqa_robustness import (  # noqa: E402
    CONDITIONS,
    OCR_MODEL_KEYS,
    _build_prompt,
    corpus_bleu4,
    exact_match,
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _sync(device: str):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()


def _reset_peak(device: str):
    if str(device).startswith("cuda") and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _peak_vram_gb(device: str) -> Optional[float]:
    if str(device).startswith("cuda") and torch.cuda.is_available():
        return torch.cuda.max_memory_allocated() / 1e9
    return None


def estimate_kv_cache_gb(model, batch_size: int, seq_len: int,
                         dtype_bytes: int = 2) -> Optional[float]:
    """Analytical KV-cache size from the LM config (marked ``(est.)`` in tables)."""
    lm = getattr(model, "language_model", model)
    cfg = getattr(lm, "config", None)
    if cfg is None:
        return None
    layers = getattr(cfg, "num_hidden_layers", None)
    heads = getattr(cfg, "num_attention_heads", None)
    kv_heads = getattr(cfg, "num_key_value_heads", heads)
    hidden = getattr(cfg, "hidden_size", None)
    if not layers or not heads or not hidden:
        return None
    head_dim = hidden // heads
    bytes_per_token = 2 * dtype_bytes * int(kv_heads) * int(head_dim) * int(layers)
    return bytes_per_token * int(batch_size) * int(seq_len) / 1e9


def vllm_status():
    """Return ``(importable, version_or_None)`` without importing vllm eagerly."""
    if importlib.util.find_spec("vllm") is None:
        return False, None
    try:
        import vllm  # noqa: F401

        return True, getattr(vllm, "__version__", "unknown")
    except Exception:
        return False, None


def _load_ocr_fields(dataset, i: int) -> Dict[str, torch.Tensor]:
    return dataset.get_ocr_fields(i)


def _format_gb(value, note=""):
    if value is None:
        return "N/A (CPU)"
    return f"{value:.3f}{note}"


# ---------------------------------------------------------------------------
# Table 1: algorithm / safety robustness comparison
# ---------------------------------------------------------------------------

def _ocr_weight_mean(model, ocr_fields=None) -> float:
    """Read ``w_ocr_mean`` from the model, with raw-confidence fallback."""
    stats = getattr(model, "last_uncertainty_stats", {}) or {}
    if "w_ocr_mean" in stats:
        return float(stats["w_ocr_mean"])
    aux = getattr(getattr(model, "connector", None), "last_aux_out", {}) or {}
    w = aux.get("w_ocr")
    if w is not None:
        mask = aux.get("ocr_mask")
        if mask is None and ocr_fields is not None:
            mask = ocr_fields.get("ocr_mask")
        if mask is not None:
            mask = mask.to(w.device).to(torch.bool)
            if mask.shape == w.shape and bool(mask.any()):
                wf = w.detach().float()
                return float(
                    (wf * mask.to(wf.dtype)).sum()
                    / mask.to(wf.dtype).sum().clamp_min(1.0)
                )
        elif w.numel() > 0:
            return float(w.float().mean())
        return 0.0
    if ocr_fields is not None and "ocr_conf" in ocr_fields:
        conf = ocr_fields["ocr_conf"]
        if conf.numel() > 0:
            return float(conf.float().mean())
    return 0.0


@torch.no_grad()
def evaluate_variant_on_condition(
    model,
    tokenizer,
    template,
    dataset,
    *,
    device: str = "cpu",
    max_samples: int = 100,
    max_new_tokens: int = 16,
    condition: str = "clean",
) -> Dict[str, float]:
    """Generate answers for one variant/condition and compute Table-1 metrics."""
    model.eval()
    preds, refs_all, w_ocrs = [], [], []
    halluc = []
    n = min(len(dataset), max_samples)
    for i in range(n):
        sample = dataset.list_data_dict[i]
        ocr_fields = _load_ocr_fields(dataset, i)
        ocr_kwargs = {
            key: ocr_fields[key].unsqueeze(0).to(device)
            for key in OCR_MODEL_KEYS
        }

        from PIL import Image

        image = Image.open(
            os.path.join(dataset.data_args.image_folder, sample["image"])
        ).convert("RGB")
        image = dataset.image_preprocess(image).to(device)

        question = sample.get("question") or sample["conversations"][0]["value"]
        prompt = _build_prompt(template, question)
        input_ids = template.tokenizer_image_token(
            prompt, tokenizer, return_tensors="pt"
        ).unsqueeze(0).to(device)

        generated = model.generate(
            inputs=input_ids,
            images=image.unsqueeze(0),
            attention_mask=torch.ones_like(input_ids),
            **ocr_kwargs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            pad_token_id=getattr(tokenizer, "pad_token_id", 0),
            eos_token_id=getattr(tokenizer, "eos_token_id", 1),
        )
        if isinstance(generated, (tuple, list)):
            generated = generated[0]
        text = tokenizer.decode(generated[0], skip_special_tokens=True)

        refs = sample.get("answers") or [sample.get("answer", "")]
        preds.append(text)
        refs_all.append(refs)

        w_ocrs.append(_ocr_weight_mean(model, ocr_fields))
        # Hallucination = confident wrong answer (wrong, non-empty, not abstaining)
        abst = is_abstention(text)
        wrong = not exact_match(text, refs)
        halluc.append(float(wrong and not abst and bool(normalize_text(text))))

    em = sum(exact_match(p, r) for p, r in zip(preds, refs_all)) / max(1, len(preds))
    return {
        "condition": condition,
        "n": len(preds),
        "em": em,
        "bleu4": corpus_bleu4(preds, refs_all),
        "w_ocr_mean": sum(w_ocrs) / max(1, len(w_ocrs)),
        "hallucination_rate": sum(halluc) / max(1, len(halluc)),
    }


def _dataset_for_condition(dataset, condition: str):
    data_args = copy.copy(dataset.data_args)
    data_args.ocr_condition = condition
    return type(dataset)(
        data_path=dataset.data_args.data_path,
        tokenizer=dataset.tokenizer,
        data_args=data_args,
    )


def build_table1(
    model_specs: Sequence[Dict],
    dataset,
    template,
    *,
    conditions: Sequence[str] = CONDITIONS,
    device: str = "cpu",
    max_samples: int = 100,
    max_new_tokens: int = 16,
    verbose: bool = True,
) -> Dict[str, object]:
    """Evaluate every (variant, condition) pair and return rows + Markdown."""
    rows = []
    datasets = {c: _dataset_for_condition(dataset, c) for c in conditions}
    for spec in model_specs:
        label, model, tokenizer = spec["label"], spec["model"], spec["tokenizer"]
        for condition in conditions:
            row = evaluate_variant_on_condition(
                model, tokenizer, template, datasets[condition],
                device=device, max_samples=max_samples,
                max_new_tokens=max_new_tokens, condition=condition,
            )
            row["model"] = label
            rows.append(row)
            if verbose:
                print(
                    f"[table1] {label:28s} {condition:16s} "
                    f"EM@1={row['em']:.3f} BLEU-4={row['bleu4']:.2f} "
                    f"w_ocr={row['w_ocr_mean']:.4f} halluc={row['hallucination_rate']:.3f}"
                )
    return {"rows": rows, "markdown": render_table1(rows)}


def render_table1(rows: Sequence[Dict]) -> str:
    lines = [
        "### Table 1 — Algorithm & Safety Robustness",
        "",
        "| Model | Condition | N | EM@1 | BLEU-4 | w_ocr_mean | Hallucination Rate |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['model']} | {r['condition']} | {r['n']} | {r['em']:.3f} | "
            f"{r['bleu4']:.3f} | {r['w_ocr_mean']:.4f} | {r['hallucination_rate']:.3f} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Table 2: inference performance benchmark
# ---------------------------------------------------------------------------

def make_bench_batch(dataset, device: str, batch_size: int) -> Dict[str, torch.Tensor]:
    """Take one real sample and replicate it to form a batch."""
    sample = dataset.list_data_dict[0]
    ocr_fields = _load_ocr_fields(dataset, 0)
    from PIL import Image

    image = Image.open(
        os.path.join(dataset.data_args.image_folder, sample["image"])
    ).convert("RGB")
    image = dataset.image_preprocess(image).to(device)

    question = sample.get("question") or sample["conversations"][0]["value"]
    # A neutral prompt: we only need realistic multimodal length, not quality.
    prompt = _build_prompt(dataset.text_preprocess.template, question)
    input_ids = dataset.text_preprocess.template.tokenizer_image_token(
        prompt, dataset.tokenizer, return_tensors="pt"
    ).unsqueeze(0).to(device)

    def rep(t):
        return t.expand(batch_size, *t.shape[1:]).contiguous()

    batch = {
        "input_ids": rep(input_ids),
        "images": rep(image.unsqueeze(0)),
        "attention_mask": torch.ones_like(rep(input_ids)),
    }
    for key in OCR_MODEL_KEYS:
        batch[key] = rep(ocr_fields[key].unsqueeze(0).to(device))
    return batch


def _generate_once(model, batch, prune: bool, max_new_tokens: int, device: str):
    ocr_kwargs = {key: batch[key] for key in OCR_MODEL_KEYS if key in batch}
    return model.generate(
        inputs=batch["input_ids"],
        images=batch["images"],
        attention_mask=batch["attention_mask"],
        **ocr_kwargs,
        prune_ocr_tokens=prune,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        num_beams=1,
        pad_token_id=getattr(model.tokenizer, "pad_token_id", 0),
        eos_token_id=getattr(model.tokenizer, "eos_token_id", 1),
    )


@torch.no_grad()
def benchmark_mode(
    model,
    tokenizer,
    dataset,
    *,
    mode: str,
    prune: bool,
    batch_sizes: Sequence[int],
    num_trials: int,
    max_new_tokens: int,
    device: str,
    warmup: int = 1,
) -> List[Dict]:
    """Measure TTFT / P50 / P99 / throughput / VRAM for one serving mode."""
    model.eval()
    rows = []
    for bs in batch_sizes:
        batch = make_bench_batch(dataset, device, bs)
        for _ in range(warmup):
            _generate_once(model, batch, prune, 1, device)

        # TTFT ~ one decode step (prefill + first token).
        _sync(device)
        t0 = time.perf_counter()
        _generate_once(model, batch, prune, 1, device)
        _sync(device)
        ttft_ms = (time.perf_counter() - t0) * 1000.0

        _reset_peak(device)
        latencies = []
        total_tokens = 0
        for _ in range(num_trials):
            _sync(device)
            t0 = time.perf_counter()
            out = _generate_once(model, batch, prune, max_new_tokens, device)
            _sync(device)
            latencies.append((time.perf_counter() - t0) * 1000.0)
            if isinstance(out, (tuple, list)):
                out = out[0]
            total_tokens += int(out.numel())
        peak = _peak_vram_gb(device)
        total_seconds = sum(latencies) / 1000.0
        throughput = total_tokens / max(total_seconds, 1e-9)

        lat = torch.tensor(latencies)
        prune_stats = dict(getattr(model, "last_prune_stats", {}) or {})
        # ``last_prune_stats`` accumulates over the batch; report per-sample.
        img_before = int(prune_stats.get("image_tokens_before", 0)) // max(1, bs)
        img_after = int(prune_stats.get("image_tokens_after", 0)) // max(1, bs)
        text_len = int(batch["input_ids"].shape[1])
        seq_est = (img_after if prune else img_before) + text_len + max_new_tokens
        kv_gb = estimate_kv_cache_gb(model, bs, seq_est)

        rows.append({
            "batch_size": int(bs),
            "mode": mode,
            "ttft_ms": float(ttft_ms),
            "p50_ms": float(lat.quantile(0.50)) if num_trials else float("nan"),
            "p99_ms": float(lat.quantile(0.99)) if num_trials else float("nan"),
            "throughput": float(throughput),
            "peak_vram_gb": peak,
            "kv_cache_gb": kv_gb,
            "image_tokens_before": int(img_before),
            "image_tokens_after": int(img_after),
            "seq_len_est": int(seq_est),
        })
        print(
            f"[table2] {mode:48s} BS={bs} TTFT={ttft_ms:.2f}ms "
            f"P50={rows[-1]['p50_ms']:.2f}ms P99={rows[-1]['p99_ms']:.2f}ms "
            f"thr={throughput:.1f} tok/s imgtok {img_before}->{img_after} "
            f"vram={'N/A' if peak is None else f'{peak:.3f}GB'}"
        )
    return rows


def build_table2(
    model,
    tokenizer,
    dataset,
    *,
    batch_sizes: Sequence[int] = (1, 4, 8),
    num_trials: int = 5,
    max_new_tokens: int = 16,
    device: str = "cpu",
) -> Dict[str, object]:
    rows = []
    rows += benchmark_mode(
        model, tokenizer, dataset, mode="HF Native (576+M)",
        prune=False, batch_sizes=batch_sizes, num_trials=num_trials,
        max_new_tokens=max_new_tokens, device=device,
    )
    rows += benchmark_mode(
        model, tokenizer, dataset, mode="Dynamic OCR Token Pruning",
        prune=True, batch_sizes=batch_sizes, num_trials=num_trials,
        max_new_tokens=max_new_tokens, device=device,
    )

    has_vllm, ver = vllm_status()
    if has_vllm:
        # The custom TinyLlava multimodal model is not a stock HF architecture,
        # so without a vLLM multimodal plugin the engine cannot serve it. Be
        # explicit rather than fabricate a vLLM number.
        mode = f"vLLM Engine (importable v{ver}; custom model unsupported -> PyTorch fallback)"
    else:
        mode = "vLLM Engine (unavailable -> PyTorch fallback)"
    rows += benchmark_mode(
        model, tokenizer, dataset, mode=mode,
        prune=False, batch_sizes=batch_sizes, num_trials=num_trials,
        max_new_tokens=max_new_tokens, device=device,
    )
    return {"rows": rows, "markdown": render_table2(rows), "vllm_available": has_vllm}


def render_table2(rows: Sequence[Dict]) -> str:
    lines = [
        "### Table 2 — AI Infra Serving Benchmark",
        "",
        "| Batch | Mode | TTFT (ms) | P50 E2E (ms) | P99 E2E (ms) | "
        "Throughput (tok/s) | Peak VRAM (GB) | KV Cache (GB) | Image Tokens |",
        "| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['batch_size']} | {r['mode']} | {r['ttft_ms']:.2f} | "
            f"{r['p50_ms']:.2f} | {r['p99_ms']:.2f} | {r['throughput']:.1f} | "
            f"{_format_gb(r['peak_vram_gb'])} | "
            f"{_format_gb(r['kv_cache_gb'], ' (est.)')} | "
            f"{r['image_tokens_before']}->{r['image_tokens_after']} |"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# End-to-end driver
# ---------------------------------------------------------------------------

def run_both_tables(
    model_specs: Sequence[Dict],
    dataset,
    template,
    *,
    conditions: Sequence[str] = CONDITIONS,
    batch_sizes: Sequence[int] = (1, 4, 8),
    num_trials: int = 5,
    max_samples: int = 100,
    max_new_tokens: int = 16,
    device: str = "cpu",
    primary_label: Optional[str] = None,
    bench_condition: str = "ocr_corrupt_50",
) -> Dict[str, object]:
    """Run Table 1 then Table 2 and return rows + Markdown for each.

    Table 2 is measured on ``bench_condition`` so the OCR-token pruning path is
    exercised on a condition with OCR boxes. If that condition is unavailable in
    the data, the supplied ``dataset`` is used.
    """
    table1 = build_table1(
        model_specs, dataset, template, conditions=conditions,
        device=device, max_samples=max_samples, max_new_tokens=max_new_tokens,
    )
    primary = None
    for spec in model_specs:
        if primary_label is None or spec["label"] == primary_label:
            primary = spec
            break

    bench_dataset = dataset
    if bench_condition and bench_condition in conditions:
        try:
            candidate = _dataset_for_condition(dataset, bench_condition)
            # Validate that the condition actually resolves before using it.
            _load_ocr_fields(candidate, 0)
            bench_dataset = candidate
        except Exception as exc:
            print(f"[table2] condition {bench_condition!r} unavailable ({exc}); "
                  "using the supplied dataset.")

    table2 = build_table2(
        primary["model"], primary["tokenizer"], bench_dataset,
        batch_sizes=batch_sizes, num_trials=num_trials,
        max_new_tokens=max_new_tokens, device=device,
    )
    return {"table1": table1, "table2": table2}


def write_tables(result: Dict, output_md: str):
    body = (
        "# Quality-Aware OCR-VLM Evaluation Tables\n\n"
        f"{result['table1']['markdown']}\n\n"
        f"{result['table2']['markdown']}\n"
    )
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(body)
    print(f"\n{body}\n[bench] wrote {output_md}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _build_real_specs(args):
    from eval_scanqa_robustness import load_model_and_tokenizer

    specs = []
    for label, path in (
        ("MLP-OCR (SFT)", args.baseline_model_path),
        ("OCR-Context (SFT)", args.model_path),
        ("OCR-Context (SFT + UG-GRPO)", args.grpo_model_path),
    ):
        if not path:
            continue
        model, tokenizer = load_model_and_tokenizer(path, args.device)
        specs.append({"label": label, "model": model, "tokenizer": tokenizer})
    if not specs:
        raise SystemExit("no model paths given")
    return specs


def _build_tiny_specs(args):
    """Offline fixture models for the smoke test / CI (no downloads)."""
    import _tiny_fixture as fx  # noqa: F401  (must import before tinyllava usage)

    grid = (8, 8)
    specs = []
    for label, connector in (
        ("MLP-OCR (SFT)", "mlp_ocr"),
        ("OCR-Context (SFT)", "ocr_context"),
        ("OCR-Context (SFT + UG-GRPO)", "ocr_context"),
    ):
        model = fx.build_tiny_model(connector, grid_size=grid)
        model.eval()
        specs.append({"label": label, "model": model, "tokenizer": model.tokenizer})
    return specs


def _tiny_dataset(args, spec):
    import _tiny_fixture as fx

    data_args = SimpleNamespace(
        data_path=args.data_path,
        image_folder=args.image_folder,
        image_aspect_ratio=args.image_aspect_ratio,
        image_processor=fx._DummyImageProcessor(),
        is_multimodal=True,
        conv_version=args.conv_version,
        is_ocr=True,
        ocr_feat_root=args.ocr_feat_root,
        ocr_condition="clean",
        ocr_embed_dim=args.ocr_embed_dim,
        ocr_vis_stat_dim=args.ocr_vis_stat_dim,
    )
    return LazySupervisedOCRDDataset(
        data_path=args.data_path, tokenizer=spec["tokenizer"], data_args=data_args
    )


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Serving benchmark + paper tables")
    p.add_argument("--model_path", default=None, help="OCR-Context SFT checkpoint")
    p.add_argument("--baseline_model_path", default=None, help="mlp_ocr SFT checkpoint")
    p.add_argument("--grpo_model_path", default=None, help="UG-GRPO checkpoint")
    p.add_argument("--data_path", required=True)
    p.add_argument("--image_folder", default=None)
    p.add_argument("--ocr_feat_root", default=None)
    p.add_argument("--ocr_embed_dim", type=int, default=2048)
    p.add_argument("--ocr_vis_stat_dim", type=int, default=2)
    p.add_argument("--image_aspect_ratio", default="square")
    p.add_argument("--conv_version", default="qwen2_instruct")
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--batch_sizes", nargs="+", type=int, default=[1, 4, 8])
    p.add_argument("--num_trials", type=int, default=5)
    p.add_argument("--max_samples", type=int, default=100)
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_md", default="benchmark_serving.md")
    p.add_argument("--tiny", action="store_true",
                   help="Use the offline tiny fixture instead of real checkpoints.")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.tiny:
        specs = _build_tiny_specs(args)
        dataset = _tiny_dataset(args, specs[1])
    else:
        specs = _build_real_specs(args)
        dataset = _build_real_dataset(args, specs[1])

    from tinyllava.data.template import TemplateFactory

    template = TemplateFactory(args.conv_version)()
    result = run_both_tables(
        specs, dataset, template,
        conditions=args.conditions,
        batch_sizes=args.batch_sizes,
        num_trials=args.num_trials,
        max_samples=args.max_samples,
        max_new_tokens=args.max_new_tokens,
        device=args.device,
        primary_label="OCR-Context (SFT)",
    )
    write_tables(result, args.output_md)
    return result


def _build_real_dataset(args, spec):
    data_args = SimpleNamespace(
        data_path=args.data_path,
        image_folder=args.image_folder or str(Path(args.data_path).parent),
        image_aspect_ratio=args.image_aspect_ratio,
        image_processor=getattr(spec["model"].vision_tower, "_image_processor", None),
        is_multimodal=True,
        conv_version=args.conv_version,
        is_ocr=True,
        ocr_feat_root=args.ocr_feat_root or str(Path(args.data_path).parent),
        ocr_condition="clean",
        ocr_embed_dim=args.ocr_embed_dim,
        ocr_vis_stat_dim=args.ocr_vis_stat_dim,
    )
    if data_args.image_processor is None:
        raise SystemExit("vision tower exposes no image processor")
    return LazySupervisedOCRDDataset(
        data_path=args.data_path, tokenizer=spec["tokenizer"], data_args=data_args
    )


if __name__ == "__main__":
    main()
