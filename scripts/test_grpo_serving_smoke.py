"""Offline smoke test for UG-GRPO (`train_grpo.py`) and serving (`benchmark_serving.py`).

Uses the tiny offline fixture in ``_tiny_fixture.py`` (no downloads, CPU only)
and verifies:

1. the three uncertainty-aware reward functions, including the ``w_P_mean``
   / ``sigma_total_mean`` threshold transitions;
2. explicit uncertainty prompt injection;
3. ``prune_background_tokens=True`` reduces the multimodal image-token count in
   both ``forward`` and ``generate`` while keeping the loss / outputs finite;
4. a real LoRA policy-gradient update (group-relative advantages + backward);
5. ``benchmark_serving.run_both_tables`` emits Table 1 and Table 2 without error.

Run from the repository root (Python 3.10):

    python scripts/test_grpo_serving_smoke.py

Exit code 0 means every check passed. All artifacts live in a temporary
directory that is removed unless ``--keep`` is given.
"""

import argparse
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import _tiny_fixture as fx  # noqa: E402  (must precede tinyllava imports)

PROJECT_ROOT = fx.PROJECT_ROOT
sys.path.insert(0, str(PROJECT_ROOT))

import benchmark_serving as bench  # noqa: E402
import prepare_scanqa_features as prep  # noqa: E402
import train_grpo as grpo  # noqa: E402
from tinyllava.data.dataset_3d import LazySupervised3DDataset  # noqa: E402
from tinyllava.data.template import TemplateFactory  # noqa: E402
from tinyllava.utils.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX  # noqa: E402

GRID = (8, 8)
POINT_DIM = fx.POINT_DIM
N_TOKENS = GRID[0] * GRID[1]


# ---------------------------------------------------------------------------
# 1. Reward functions
# ---------------------------------------------------------------------------

def test_rewards():
    # uncertainty_calibrated_accuracy_reward: +1.0 / +1.5 / -1.0 / 0.0
    assert grpo.uncertainty_calibrated_accuracy_reward("gray", ["gray"], 0.8) == 1.0
    assert grpo.uncertainty_calibrated_accuracy_reward("the chair is gray", ["gray"], 0.6) == 1.0
    assert grpo.uncertainty_calibrated_accuracy_reward("banana", ["gray"], 0.8) == 0.0
    assert grpo.uncertainty_calibrated_accuracy_reward("gray", ["gray"], 0.30) == 1.5
    assert grpo.uncertainty_calibrated_accuracy_reward("banana", ["gray"], 0.30) == -1.0
    # Threshold is exactly 0.45 (>= reliable, < degraded).
    assert grpo.uncertainty_calibrated_accuracy_reward("gray", ["gray"], 0.45) == 1.0
    assert grpo.uncertainty_calibrated_accuracy_reward("gray", ["gray"], 0.449) == 1.5

    # honest_abstention_reward: +0.8 only under extreme sigma AND an abstention.
    assert grpo.honest_abstention_reward("I am uncertain about this", 2.0) == 0.8
    assert grpo.honest_abstention_reward("limited visual cues here", 2.0) == 0.8
    assert grpo.honest_abstention_reward("gray", 2.0) == 0.0
    assert grpo.honest_abstention_reward("I am uncertain", 0.1) == 0.0

    # token_f1_and_concise_reward: F1 + 0.2 when <= 15 words.
    short = grpo.token_f1_and_concise_reward("the chair is gray", ["the chair is gray"])
    assert abs(short - 1.2) < 1e-6, short
    long_pred = " ".join(["word"] * 20)
    long_score = grpo.token_f1_and_concise_reward(long_pred, [long_pred])
    assert abs(long_score - 1.0) < 1e-6, long_score
    assert grpo.token_f1_and_concise_reward("banana", ["gray"]) == 0.2  # F1=0, concise bonus

    # combined reward dict
    r = grpo.compute_rewards("gray", ["gray"], 0.30, 2.0)
    assert r["accuracy"] == 1.5 and r["abstention"] == 0.0
    assert abs(r["f1_concise"] - 1.2) < 1e-6
    assert abs(r["total"] - (1.5 + 0.0 + 1.2)) < 1e-6

    # explicit uncertainty prompting
    assert grpo.sensor_health_tag(0.60) == grpo.RELIABLE_TAG
    degraded = grpo.sensor_health_tag(0.30)
    assert "degraded" in degraded and "w_P=0.30" in degraded, degraded
    assert "avoid guessing" in degraded
    injected = grpo.inject_uncertainty_prompt("<image>\nWhat color?", 0.30)
    assert injected.startswith("[Sensor: 3D degraded")
    print("[1/5] reward functions + prompt injection ....... PASS")


# ---------------------------------------------------------------------------
# 2. Dynamic token pruning (forward + generate)
# ---------------------------------------------------------------------------

def make_multimodal_batch(seq_len=6):
    g = torch.Generator().manual_seed(0)
    input_ids = torch.randint(2, 120, (1, seq_len), generator=g)
    input_ids[0, 1] = IMAGE_TOKEN_INDEX
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :3] = IGNORE_INDEX
    images = torch.randn(1, 3, 32, 32, generator=g)
    pt_tokens = torch.randn(1, N_TOKENS, POINT_DIM, generator=g)
    ys, xs = torch.meshgrid(torch.arange(GRID[0]), torch.arange(GRID[1]), indexing="ij")
    patch_coords = torch.stack([ys.flatten(), xs.flatten()], dim=-1).unsqueeze(0).contiguous()
    token_mask = torch.ones(1, N_TOKENS, dtype=torch.bool)
    token_has_point = torch.zeros(1, N_TOKENS, dtype=torch.bool)
    # Rows 1-2 of the 8x8 grid carry points; the 1-ring context widens this.
    token_has_point[0, 8:24] = True
    return dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        images=images,
        pt_tokens=pt_tokens,
        patch_coords=patch_coords,
        token_mask=token_mask,
        token_has_point=token_has_point,
    )


def test_pruning():
    model = fx.build_tiny_model("oqpf_gpoe", grid_size=GRID, point_dim=POINT_DIM)
    model.eval()
    batch = make_multimodal_batch()

    with torch.no_grad():
        out_native = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            labels=batch["labels"], images=batch["images"],
            pt_tokens=batch["pt_tokens"], patch_coords=batch["patch_coords"],
            token_mask=batch["token_mask"], token_has_point=batch["token_has_point"],
            prune_background_tokens=False,
        )
    native = dict(model.last_prune_stats)
    assert native["image_tokens_before"] == N_TOKENS
    assert native["image_tokens_after"] == N_TOKENS
    assert torch.isfinite(out_native.loss)

    stats = model.last_uncertainty_stats
    assert set(("w_P_mean", "sigma_total_mean")).issubset(stats), stats

    with torch.no_grad():
        out_pruned = model(
            input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
            labels=batch["labels"], images=batch["images"],
            pt_tokens=batch["pt_tokens"], patch_coords=batch["patch_coords"],
            token_mask=batch["token_mask"], token_has_point=batch["token_has_point"],
            prune_background_tokens=True,
        )
    pruned = dict(model.last_prune_stats)
    assert pruned["image_tokens_before"] == N_TOKENS, pruned
    assert 0 < pruned["image_tokens_after"] < N_TOKENS, pruned
    assert torch.isfinite(out_pruned.loss)
    assert out_pruned.logits.shape[1] < out_native.logits.shape[1], (
        out_pruned.logits.shape, out_native.logits.shape
    )

    # Training must never prune even if the flag is set.
    model.train()
    out_train = model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"],
        labels=batch["labels"], images=batch["images"],
        pt_tokens=batch["pt_tokens"], patch_coords=batch["patch_coords"],
        token_mask=batch["token_mask"], token_has_point=batch["token_has_point"],
        prune_background_tokens=True,
    )
    assert model.last_prune_stats["image_tokens_after"] == N_TOKENS, model.last_prune_stats
    assert torch.isfinite(out_train.loss)
    model.eval()

    # Generation with pruning still produces finite tokens.
    gen = model.generate(
        inputs=batch["input_ids"], images=batch["images"],
        attention_mask=batch["attention_mask"],
        pt_tokens=batch["pt_tokens"], patch_coords=batch["patch_coords"],
        token_mask=batch["token_mask"], token_has_point=batch["token_has_point"],
        prune_background_tokens=True, max_new_tokens=2, do_sample=False,
        pad_token_id=0, eos_token_id=1,
    )
    assert gen.numel() > 0 and model.last_prune_stats["image_tokens_after"] < N_TOKENS
    print(
        f"[2/5] pruning forward/generate ............... PASS "
        f"(image tokens {pruned['image_tokens_before']} -> {pruned['image_tokens_after']})"
    )


# ---------------------------------------------------------------------------
# 3. LoRA GRPO policy-gradient update
# ---------------------------------------------------------------------------

def test_lora_grpo_update():
    model = fx.build_tiny_model("oqpf_gpoe", grid_size=GRID, point_dim=POINT_DIM)
    grpo.attach_lora(model, r=4, alpha=8,
                     target_modules=["q_proj", "k_proj", "v_proj", "o_proj"])
    real_lora = grpo.has_lora_params(model)
    if not real_lora:
        print("      NOTE: peft stub detected; unfreezing connector for update.")
        for p in model.connector.parameters():
            p.requires_grad_(True)
    params = grpo.trainable_parameters(model)
    assert params, "no trainable parameters after attach_lora"

    batch = make_multimodal_batch()
    sample = {
        "question": "<image>\nWhat color is the chair?",
        "gold_answers": ["gray"],
        "images": batch["images"],
        "pt_tokens": batch["pt_tokens"],
        "patch_coords": batch["patch_coords"],
        "token_mask": batch["token_mask"],
        "token_has_point": batch["token_has_point"],
    }
    template = TemplateFactory("qwen2_instruct")()

    stats = grpo.compute_scene_uncertainty(model, sample)
    assert "w_P_mean" in stats and "sigma_total_mean" in stats, stats
    prompt = grpo.inject_uncertainty_prompt(sample["question"], stats["w_P_mean"])
    input_ids = grpo.build_prompt_ids(model.tokenizer, template, prompt, "cpu")

    candidates = ["gray", "the chair is gray", "I am uncertain", "banana"]
    # Numeric group check before the optimiser step.
    rewards = [
        grpo.compute_rewards(c, sample["gold_answers"],
                             stats["w_P_mean"], stats["sigma_total_mean"])["total"]
        for c in candidates
    ]
    adv = grpo.group_relative_advantages(rewards)
    assert float(adv.abs().sum()) > 0, rewards

    init = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    optimizer = torch.optim.AdamW(params, lr=1e-2)
    metrics = grpo.grpo_update_from_candidates(
        model, sample, input_ids, candidates, optimizer,
        stats["w_P_mean"], stats["sigma_total_mean"],
    )
    assert torch.isfinite(torch.tensor(metrics["loss"])), metrics
    assert metrics["reward_std"] > 1e-6, metrics
    assert metrics["advantage_abs_mean"] > 1e-6, metrics

    changed = any(
        not torch.equal(init[n], p.detach())
        for n, p in model.named_parameters() if n in init
    )
    assert changed, "policy-gradient step did not update any trainable parameter"
    print(
        f"[3/5] LoRA policy-gradient update ............ PASS "
        f"(loss={metrics['loss']:+.4f}, reward_std={metrics['reward_std']:.3f}, "
        f"lora={'yes' if real_lora else 'stub-fallback'})"
    )

    # Full self-contained loop (prompt injection + fixed candidates) on 1 prompt.
    summary = grpo.run_self_contained_grpo(
        model, [sample], num_generations=4, max_steps=1,
        lr=1e-2, device="cpu", template=template, candidates=candidates,
        log_fn=lambda m: None,
    )
    assert summary["steps"] == 1 and len(summary["history"]) == 1
    assert summary["history"][0]["w_P_mean"] == stats["w_P_mean"]
    return sample, input_ids, template


def test_generation_sampling(sample, input_ids, template):
    # Sampling path on a fresh (non-LoRA) model to exercise model.generate.
    model = fx.build_tiny_model("oqpf_gpoe", grid_size=GRID, point_dim=POINT_DIM)
    model.eval()
    answers = grpo.sample_candidates(
        model, sample, input_ids, num_generations=2, max_new_tokens=2,
        temperature=1.0, top_p=0.95,
    )
    assert len(answers) == 2 and all(isinstance(a, str) for a in answers), answers
    print(f"[4/5] group sampling (num_generations=2) ..... PASS ({answers})")


# ---------------------------------------------------------------------------
# 4. Benchmark tables
# ---------------------------------------------------------------------------

def make_tiny_dataset(data_path, data_dir):
    data_args = SimpleNamespace(
        data_path=data_path,
        image_folder=data_dir,
        image_aspect_ratio="square",
        image_processor=fx._DummyImageProcessor(),
        is_multimodal=True,
        conv_version="qwen2_instruct",
        point_feat_root=data_dir,
        point_condition="clean",
        point_grid_size=f"{GRID[0]},{GRID[1]}",
        point_feature_dim=POINT_DIM,
    )
    tokenizer = fx._CharTokenizer()
    return LazySupervised3DDataset(data_path=data_path, tokenizer=tokenizer, data_args=data_args)


def test_benchmark_tables(workdir):
    data_dir = os.path.join(workdir, "bench_data")
    prep.main([
        "--dummy_mode", "--output_dir", data_dir,
        "--dummy_train_samples", "4", "--dummy_eval_samples", "3",
        "--dummy_image_size", "32", "--grid_size", str(GRID[0]),
        "--point_dim", str(POINT_DIM), "--seed", "0",
    ])
    eval_json = os.path.join(data_dir, "scanqa_eval.json")
    dataset = make_tiny_dataset(eval_json, data_dir)

    specs = []
    for label, connector in (
        ("MLP-3D (SFT)", "mlp_3d"),
        ("OQPF-gPoE (SFT)", "oqpf_gpoe"),
        ("OQPF-gPoE (SFT + UG-GRPO)", "oqpf_gpoe"),
    ):
        m = fx.build_tiny_model(connector, grid_size=GRID, point_dim=POINT_DIM)
        m.eval()
        specs.append({"label": label, "model": m, "tokenizer": m.tokenizer})

    template = TemplateFactory("qwen2_instruct")()
    result = bench.run_both_tables(
        specs, dataset, template,
        conditions=list(bench.CONDITIONS),
        batch_sizes=(1, 4, 8),
        num_trials=1,
        max_samples=2,
        max_new_tokens=2,
        device="cpu",
        primary_label="OQPF-gPoE (SFT)",
    )
    md1 = result["table1"]["markdown"]
    md2 = result["table2"]["markdown"]
    assert "Table 1" in md1 and "Hallucination Rate" in md1
    assert "Table 2" in md2 and "TTFT (ms)" in md2 and "KV Cache (GB)" in md2
    assert "Sparse" not in md1  # condition names are the canonical ids
    for cond in bench.CONDITIONS:
        assert cond in md1, cond
    # vLLM must be reported explicitly (available or labelled fallback).
    assert "vLLM Engine" in md2
    assert "N/A (CPU)" in md2 or "est." in md2

    out_md = os.path.join(workdir, "tables.md")
    bench.write_tables(result, out_md)
    assert os.path.isfile(out_md)
    print("[5/5] benchmark tables (Table 1 + Table 2) .... PASS")

    # Secondary check: the pruning mode really shrank the image-token budget.
    pruned_rows = [r for r in result["table2"]["rows"] if "Pruning" in r["mode"]]
    assert pruned_rows
    for r in pruned_rows:
        assert r["image_tokens_after"] < r["image_tokens_before"], r
    return md1, md2


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true")
    args_cli = parser.parse_args()

    workdir = tempfile.mkdtemp(prefix="qav3d_grpo_serving_")
    print(f"[smoke] workdir: {workdir}")
    try:
        test_rewards()
        test_pruning()
        sample, input_ids, template = test_lora_grpo_update()
        test_generation_sampling(sample, input_ids, template)
        md1, md2 = test_benchmark_tables(workdir)
        print("\n===== Table 1 =====\n" + md1)
        print("\n===== Table 2 =====\n" + md2)
        print("\nSMOKE TEST PASSED")
    finally:
        if args_cli.keep:
            print(f"[smoke] kept workdir: {workdir}")
        else:
            shutil.rmtree(workdir, ignore_errors=True)


if __name__ == "__main__":
    main()