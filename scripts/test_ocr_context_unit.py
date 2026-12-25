"""Unit tests for the 4 self-review items of the OCR adapter refactor.

1. Information leakage / gradient isolation (w_ocr text-only; beta & gate detach).
2. M=0 and variable-length OCR masks (no NaN, RGB-only fallback, stats defaults).
3. CLIP preprocessing (resize+center-crop / pad / direct-resize) vs OCR box alignment.
4. UG-GRPO prompt/reward replacements and OCR-token dynamic pruning.

Run from the repository root (Python 3.10)::

    python scripts/test_ocr_context_unit.py
"""

import sys
from pathlib import Path
from types import SimpleNamespace

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402

import _tiny_fixture as fx  # noqa: E402  (must come before tinyllava imports)

PROJECT_ROOT = fx.PROJECT_ROOT
sys.path.insert(0, str(PROJECT_ROOT))

from oqpf.ocr_context import OCRContextGatedModule  # noqa: E402
from oqpf.ocr_features import (  # noqa: E402
    boxes_to_canvas,
    build_canvas_image,
    image_geometry,
    local_visual_stats,
)
from tinyllava.utils.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX  # noqa: E402


# ---------------------------------------------------------------------------
# 1. Information leakage + gradient isolation
# ---------------------------------------------------------------------------

def test_information_leakage_and_detach():
    torch.manual_seed(0)
    mod = OCRContextGatedModule(
        vision_dim=64, ocr_dim=32, vis_stat_dim=2, hidden_dim=16,
        llm_dim=32, num_heads=4, grid_size=(4, 4), dropout=0.0,
    ).eval()
    b, m, n = 2, 3, 16
    g = torch.Generator().manual_seed(1)
    rgb_a = torch.randn(b, n, 64, generator=g)
    embeds = torch.randn(b, m, 32, generator=g)
    boxes = torch.tensor([
        [[0.1, 0.1, 0.4, 0.4], [0.5, 0.2, 0.9, 0.5], [0.2, 0.6, 0.6, 0.9]],
        [[0.2, 0.2, 0.7, 0.5], [0.0, 0.0, 0.3, 0.3], [0.4, 0.4, 0.8, 0.8]],
    ])
    conf = torch.rand(b, m, 1, generator=g)
    stats_a = torch.rand(b, m, 2, generator=g)
    mask = torch.ones(b, m, dtype=torch.bool)

    with torch.no_grad():
        out_a = mod(rgb_a, embeds, boxes, conf, stats_a, mask)
        w_ocr_a = mod.last_aux_out["w_ocr"].detach().clone()
        w_vis_a = mod.last_aux_out["w_vis"].detach().clone()
        # Counterfactual: change only visual inputs (RGB + visual stats).
        rgb_b = rgb_a + 7.5 * torch.randn(b, n, 64, generator=g)
        stats_b = 1.0 - stats_a
        out_b = mod(rgb_b, embeds, boxes, conf, stats_b, mask)
        w_ocr_b = mod.last_aux_out["w_ocr"].detach().clone()
        w_vis_b = mod.last_aux_out["w_vis"].detach().clone()
    assert torch.equal(w_ocr_a, w_ocr_b), (
        "w_ocr changed when only visual inputs changed -> leakage"
    )
    assert not torch.equal(w_vis_a, w_vis_b), "w_vis should depend on visual inputs"
    assert out_a.shape == (b, n + m, 32) and torch.isfinite(out_a).all()

    # LM-only path: w_ocr and w_vis heads must receive no gradient.
    mod.train()
    mod.zero_grad(set_to_none=True)
    rgb_c = rgb_a.clone().requires_grad_(True)
    out = mod(rgb_c, embeds, boxes, conf, stats_a, mask)
    out.sum().backward()
    assert mod.ocr_quality_head[-1].weight.grad is None, "w_ocr head leaked LM grad"
    assert mod.vis_quality_head[-1].weight.grad is None, "w_vis head leaked LM grad"
    assert mod.alpha.grad is not None, "alpha (beta scale) must receive gradient"
    assert rgb_c.grad is not None and rgb_c.grad.abs().sum() > 0

    # Auxiliary losses must train the respective quality heads.
    mod.zero_grad(set_to_none=True)
    out = mod(rgb_a, embeds, boxes, conf, stats_a, mask)
    w_ocr = mod.last_aux_out["w_ocr"]
    s_ocr = torch.rand(b, m).to(w_ocr.device)
    q_loss = F.smooth_l1_loss(w_ocr[mask], s_ocr[mask])
    q_loss.backward()
    assert mod.ocr_quality_head[-1].weight.grad is not None
    assert mod.vis_quality_head[-1].weight.grad is None

    mod.zero_grad(set_to_none=True)
    out = mod(rgb_a, embeds, boxes, conf, stats_a, mask)
    w_vis = mod.last_aux_out["w_vis"]
    s_vis = torch.rand(b, m).to(w_vis.device)
    v_loss = F.mse_loss(w_vis[mask], s_vis[mask])
    v_loss.backward()
    assert mod.vis_quality_head[-1].weight.grad is not None
    assert mod.ocr_quality_head[-1].weight.grad is None
    print("[1/4] information leakage + detach isolation ... PASS")


# ---------------------------------------------------------------------------
# 2. M=0 and variable masks
# ---------------------------------------------------------------------------

def test_m0_and_variable_mask():
    torch.manual_seed(2)
    mod = OCRContextGatedModule(
        vision_dim=64, ocr_dim=32, vis_stat_dim=2, hidden_dim=16,
        llm_dim=32, num_heads=4, grid_size=(4, 4), dropout=0.0,
    ).eval()
    b, n = 2, 16
    rgb = torch.randn(b, n, 64)
    # M == 0
    out0 = mod(
        rgb,
        torch.zeros(b, 0, 32), torch.zeros(b, 0, 4),
        torch.zeros(b, 0, 1), torch.zeros(b, 0, 2),
        torch.zeros(b, 0, dtype=torch.bool),
    )
    assert out0.shape == (b, n, 32) and torch.isfinite(out0).all()
    assert mod.last_aux_out["w_ocr"].shape == (b, 0)
    assert mod.last_aux_out["ocr_mask"].shape == (b, 0)

    # M == 3, sample 1 fully masked.
    m = 3
    embeds = torch.randn(b, m, 32)
    boxes = torch.rand(b, m, 4).sort(dim=-1).values
    boxes = torch.stack(
        [boxes[..., 0], boxes[..., 1], boxes[..., 2] + 0.5, boxes[..., 3] + 0.5], dim=-1
    ).clamp(0, 1)
    conf = torch.rand(b, m, 1)
    stats = torch.rand(b, m, 2)
    mask = torch.zeros(b, m, dtype=torch.bool)
    mask[0, :2] = True
    out = mod(rgb, embeds, boxes, conf, stats, mask)
    assert out.shape == (b, n + m, 32) and torch.isfinite(out).all(), out
    assert torch.isfinite(mod.last_aux_out["w_ocr"]).all()
    assert torch.isfinite(mod.last_aux_out["w_vis"]).all()

    # Model-level M=0 batch -> RGB-only path, default uncertain stats.
    model = fx.build_tiny_model("ocr_context", grid_size=(8, 8))
    model.eval()
    h = fx.HIDDEN_SIZE
    input_ids = torch.randint(2, 120, (1, 6))
    input_ids[0, 1] = IMAGE_TOKEN_INDEX
    labels = input_ids.clone()
    labels[:, :3] = IGNORE_INDEX
    images = torch.randn(1, 3, 32, 32)
    n_tokens = 64
    out_m0 = model(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        labels=labels,
        images=images,
        ocr_embeds=torch.zeros(1, 0, fx.OCR_EMBED_DIM),
        ocr_boxes=torch.zeros(1, 0, 4),
        ocr_conf=torch.zeros(1, 0, 1),
        ocr_vis_stats=torch.zeros(1, 0, fx.OCR_VIS_STAT_DIM),
        ocr_mask=torch.zeros(1, 0, dtype=torch.bool),
    )
    assert torch.isfinite(out_m0.loss)
    assert model.last_prune_stats["image_tokens_before"] == n_tokens
    assert model.last_prune_stats["image_tokens_after"] == n_tokens
    stats = model.last_uncertainty_stats
    assert stats["w_ocr_mean"] == 0.0, stats
    assert stats["w_vis_mean"] == 0.0, stats
    assert stats["uncertainty_mean"] == 1.0, stats
    print("[2/4] M=0 / variable OCR masks ................ PASS")


# ---------------------------------------------------------------------------
# 3. CLIP preprocessing vs OCR box alignment
# ---------------------------------------------------------------------------

def test_clip_preprocessing_box_alignment():
    center_crop_proc = SimpleNamespace(
        size={"shortest_edge": 336},
        crop_size={"height": 336, "width": 336},
        do_center_crop=True,
    )
    # Non-square image 640x480 (W x H): scale=0.7, resized 448x336, cx=56, cy=0.
    boxes = torch.tensor([[100.0, 60.0, 300.0, 240.0]])
    norm, valid = boxes_to_canvas(boxes, (640, 480), center_crop_proc, "square")
    expected = torch.tensor([[14.0 / 336, 42.0 / 336, 154.0 / 336, 168.0 / 336]])
    assert torch.allclose(norm, expected, atol=1e-5), (norm, expected)
    assert bool(valid[0])

    pad_proc = SimpleNamespace(
        size={"shortest_edge": 336},
        crop_size={"height": 336, "width": 336},
        do_center_crop=True,
    )
    norm_pad, valid_pad = boxes_to_canvas(boxes, (640, 480), pad_proc, "pad")
    # pad to 640x640: ox=0, oy=80, scale=336/640=0.525.
    s = 336.0 / 640.0
    expected_pad = torch.tensor([
        [100.0 * s / 336, (60.0 + 80.0) * s / 336,
         300.0 * s / 336, (240.0 + 80.0) * s / 336]
    ])
    assert torch.allclose(norm_pad, expected_pad, atol=1e-5), (norm_pad, expected_pad)
    assert bool(valid_pad[0])

    dummy_proc = SimpleNamespace(
        size={"height": 32, "width": 32},
        crop_size={"height": 32, "width": 32},
        do_center_crop=False,
        image_mean=[0.5, 0.5, 0.5],
    )
    norm_dummy, valid_dummy = boxes_to_canvas(
        torch.tensor([[16.0, 8.0, 48.0, 24.0]]), (64, 32), dummy_proc, "square"
    )
    assert torch.allclose(
        norm_dummy, torch.tensor([[0.25, 0.25, 0.75, 0.75]]), atol=1e-6
    )
    assert bool(valid_dummy[0])

    # Completely outside the centre crop -> invalid after clipping.
    outside = torch.tensor([[0.0, 0.0, 10.0, 10.0]])
    _, valid_o = boxes_to_canvas(outside, (640, 480), center_crop_proc, "square")
    assert not bool(valid_o[0])

    try:
        image_geometry((640, 480), center_crop_proc, "anyres")
        raise AssertionError("anyres must raise NotImplementedError")
    except NotImplementedError:
        pass

    # Local visual stats: flat region vs high-contrast region + height channel.
    img = Image.new("RGB", (32, 32), (128, 128, 128))
    checker = torch.zeros(32, 16, 3, dtype=torch.uint8)
    for y in range(32):
        for x in range(16):
            v = 255 if (x + y) % 2 == 0 else 0
            checker[y, x] = v
    img.paste(Image.fromarray(checker.numpy()), (16, 0))
    canvas, geom = build_canvas_image(img, dummy_proc, "square")
    bxs = torch.tensor([
        [0.05, 0.05, 0.45, 0.45],   # flat, smaller
        [0.55, 0.05, 0.95, 0.95],   # checker, larger
    ])
    stats, target = local_visual_stats(canvas, bxs)
    assert stats.shape == (2, 2) and target.shape == (2, 1)
    assert (stats >= 0).all() and (stats <= 1).all()
    assert (target >= 0).all() and (target <= 1).all()
    assert stats[1, 0] > stats[0, 0], "larger box must have larger height channel"
    assert stats[1, 1] > stats[0, 1], "checkerboard must have larger Laplacian stat"
    assert target[1, 0] > target[0, 0]
    print("[3/4] CLIP preprocessing / OCR box alignment ... PASS")


# ---------------------------------------------------------------------------
# 4. UG-GRPO replacement + OCR token pruning
# ---------------------------------------------------------------------------

def _make_model_batch(m=3, low_ocr=True):
    g = torch.Generator().manual_seed(0)
    input_ids = torch.randint(2, 120, (1, 6), generator=g)
    input_ids[0, 1] = IMAGE_TOKEN_INDEX
    labels = input_ids.clone()
    labels[:, :3] = IGNORE_INDEX
    images = torch.randn(1, 3, 32, 32, generator=g)
    boxes = torch.tensor([[
        [0.1, 0.1, 0.4, 0.4], [0.5, 0.2, 0.9, 0.5], [0.2, 0.6, 0.6, 0.9]
    ]])[:1, :m]
    return dict(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        labels=labels,
        images=images,
        ocr_embeds=torch.randn(1, m, fx.OCR_EMBED_DIM, generator=g),
        ocr_boxes=boxes,
        ocr_conf=torch.rand(1, m, 1, generator=g),
        ocr_vis_stats=torch.rand(1, m, fx.OCR_VIS_STAT_DIM, generator=g),
        ocr_mask=torch.ones(1, m, dtype=torch.bool),
        ocr_quality_target=torch.rand(1, m, 1, generator=g),
        ocr_quality_mask=torch.ones(1, m, dtype=torch.bool),
        ocr_vis_target=torch.rand(1, m, 1, generator=g),
    )


def test_grpo_and_pruning_replacement():
    import train_grpo as grpo

    # Thresholds: 0.45 reliable boundary.
    assert grpo.DEGRADED_WOCR_THRESHOLD == 0.45
    assert grpo.DEFAULT_UNCERTAINTY_THRESHOLD == 0.5
    assert grpo.uncertainty_calibrated_accuracy_reward("gray", ["gray"], 0.45) == 1.0
    assert grpo.uncertainty_calibrated_accuracy_reward("gray", ["gray"], 0.449) == 1.5
    assert grpo.uncertainty_calibrated_accuracy_reward("banana", ["gray"], 0.30) == -1.0
    assert grpo.honest_abstention_reward("I am uncertain", 0.6) == 0.8
    assert grpo.honest_abstention_reward("I am uncertain", 0.4) == 0.0
    assert grpo.RELIABLE_TAG == "[OCR: reliable]"
    degraded = grpo.sensor_health_tag(0.30)
    assert degraded.startswith("[OCR: degraded") and "w_ocr=0.30" in degraded, degraded
    assert "avoid guessing" in degraded
    injected = grpo.inject_uncertainty_prompt("<image>\nWhat color?", 0.30)
    assert injected.startswith("[OCR: degraded")
    assert grpo.inject_uncertainty_prompt("q", 0.60).startswith("[OCR: reliable]")

    # Pruning: all 576 (tiny 64) RGB tokens always kept; low-w_ocr OCR pruned.
    n_tokens = 64
    model = fx.build_tiny_model("ocr_context", grid_size=(8, 8))
    core = model.connector._connector
    with torch.no_grad():
        core.ocr_quality_head[-1].weight.zero_()
        core.ocr_quality_head[-1].bias.fill_(-2.0)  # sigmoid(-2)=0.119 < 0.3
    model.eval()
    batch = _make_model_batch(m=3)
    with torch.no_grad():
        out_native = model(**batch, prune_ocr_tokens=False)
    native = dict(model.last_prune_stats)
    assert native["image_tokens_before"] == n_tokens + 3, native
    assert native["image_tokens_after"] == n_tokens + 3, native
    assert model.last_uncertainty_stats["w_ocr_mean"] < 0.3

    with torch.no_grad():
        out_pruned = model(**batch, prune_ocr_tokens=True)
    pruned = dict(model.last_prune_stats)
    assert pruned["image_tokens_before"] == n_tokens + 3, pruned
    assert pruned["image_tokens_after"] == n_tokens, pruned  # all OCR dropped, RGB kept
    assert out_pruned.logits.shape[1] < out_native.logits.shape[1]

    # High w_ocr -> nothing pruned.
    with torch.no_grad():
        core.ocr_quality_head[-1].bias.fill_(2.0)  # sigmoid(2)=0.88 >= 0.3
        model(**batch, prune_ocr_tokens=True)
    keep = dict(model.last_prune_stats)
    assert keep["image_tokens_after"] == n_tokens + 3, keep

    # Training must never prune even when the flag is set.
    model.train()
    with torch.no_grad():
        core.ocr_quality_head[-1].bias.fill_(-2.0)
        model(**batch, prune_ocr_tokens=True)
    train_stats = dict(model.last_prune_stats)
    assert train_stats["image_tokens_after"] == n_tokens + 3, train_stats
    print("[4/4] UG-GRPO replacement + OCR pruning ...... PASS")


def test_qwen_native_zero_init_residual():
    torch.manual_seed(3)
    # Real-width projection check: 2048-d Qwen OCR embedding + box(4) + conf(1).
    full = OCRContextGatedModule(
        vision_dim=64, ocr_dim=2048, vis_stat_dim=2, hidden_dim=16,
        llm_dim=2048, num_heads=4, grid_size=(4, 4), dropout=0.0,
    )
    assert full.ocr_token_proj[0].in_features == 2053
    assert full.ocr_quality_head[0].in_features == 2053
    assert torch.count_nonzero(full.zero_init_proj[-1].weight) == 0
    assert torch.count_nonzero(full.zero_init_proj[-1].bias) == 0

    # Small module forward: at initialization the residual branch is exactly
    # zero, so z == ocr_embeds before the master gate.
    mod = OCRContextGatedModule(
        vision_dim=64, ocr_dim=32, vis_stat_dim=2, hidden_dim=16,
        llm_dim=32, num_heads=4, grid_size=(4, 4), dropout=0.0,
    ).eval()
    assert mod.ocr_token_proj[0].in_features == 37
    b, m, n = 2, 3, 16
    g = torch.Generator().manual_seed(4)
    rgb = torch.randn(b, n, 64, generator=g)
    embeds = torch.randn(b, m, 32, generator=g)
    boxes = torch.tensor([
        [[0.1, 0.1, 0.4, 0.4], [0.5, 0.2, 0.9, 0.5], [0.2, 0.6, 0.6, 0.9]],
        [[0.2, 0.2, 0.7, 0.5], [0.0, 0.0, 0.3, 0.3], [0.4, 0.4, 0.8, 0.8]],
    ])
    conf = torch.rand(b, m, 1, generator=g)
    stats = torch.rand(b, m, 2, generator=g)
    mask = torch.ones(b, m, dtype=torch.bool)
    h = torch.randn(b, m, 16)
    assert torch.count_nonzero(mod.zero_init_proj(h)) == 0

    # Force the master gate to ~1 for clear boxes: with zero residual, the
    # output OCR tokens must be the untouched Qwen OCR embeddings.
    with torch.no_grad():
        mod.ocr_quality_head[-1].weight.zero_()
        mod.ocr_quality_head[-1].bias.fill_(20.0)
        out = mod(rgb, embeds, boxes, conf, stats, mask)
        ocr_part = out[:, n:, :]
        rel_err = (ocr_part - embeds).abs().max() / embeds.abs().max().clamp_min(1e-6)
        assert float(rel_err) < 2e-4, float(rel_err)

    # Mismatched native space must be rejected instead of silently failing.
    try:
        OCRContextGatedModule(
            vision_dim=64, ocr_dim=32, hidden_dim=16, llm_dim=64,
            num_heads=4, grid_size=(4, 4),
        )
        raise AssertionError("mismatched ocr_dim/llm_dim must raise")
    except ValueError:
        pass
    print("[zero-init] native 2053-d input + Qwen residual ... PASS")


def test_cross_visual_stream_option():
    common = dict(
        vision_dim=64, ocr_dim=32, vis_stat_dim=2, hidden_dim=16,
        llm_dim=32, num_heads=4, grid_size=(4, 4), dropout=0.0,
    )
    mod_llm = OCRContextGatedModule(**common, cross_use_rgb_llm=True).eval()
    mod_clip = OCRContextGatedModule(**common, cross_use_rgb_llm=False).eval()
    assert mod_llm.cross_use_rgb_llm is True
    assert mod_clip.cross_use_rgb_llm is False
    # rgb_llm stream lives in Qwen/LLM width; raw CLIP stream uses vision_dim.
    assert mod_llm.k_cross[1].in_features == 32
    assert mod_llm.v_cross[1].in_features == 32
    assert mod_clip.k_cross[1].in_features == 64
    assert mod_clip.v_cross[1].in_features == 64

    torch.manual_seed(5)
    b, m, n = 2, 3, 16
    rgb = torch.randn(b, n, 64)
    embeds = torch.randn(b, m, 32)
    boxes = torch.tensor([
        [[0.1, 0.1, 0.4, 0.4], [0.5, 0.2, 0.9, 0.5], [0.2, 0.6, 0.6, 0.9]],
        [[0.2, 0.2, 0.7, 0.5], [0.0, 0.0, 0.3, 0.3], [0.4, 0.4, 0.8, 0.8]],
    ])
    conf = torch.rand(b, m, 1)
    stats = torch.rand(b, m, 2)
    mask = torch.ones(b, m, dtype=torch.bool)
    with torch.no_grad():
        out = mod_llm(rgb, embeds, boxes, conf, stats, mask)
    assert out.shape == (b, n + m, 32) and torch.isfinite(out).all()
    print("[cross-rgbllm] k/v stream option ................ PASS")


def main():
    test_information_leakage_and_detach()
    test_m0_and_variable_mask()
    test_clip_preprocessing_box_alignment()
    test_grpo_and_pruning_replacement()
    test_qwen_native_zero_init_residual()
    test_cross_visual_stream_option()
    print("\nOCR CONTEXT UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
