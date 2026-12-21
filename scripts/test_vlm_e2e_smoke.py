"""End-to-end smoke test for the OCR region-context VLM forward pass.

Uses the tiny offline fixture in ``_tiny_fixture.py`` (no downloads) to verify:

* standard text+image VLM forward works (M=0 / no OCR inputs);
* OCR context forward with variable per-sample ``M`` works;
* ``L_quality`` (masked SmoothL1) + ``L_vis_quality`` (masked MSE) are added to
  the CE loss exactly, and gradients reach both quality heads;
* LM-only loss does NOT backprop into ``w_ocr`` / ``w_vis`` heads (detached);
* identity connector ignores OCR inputs; ``mlp_ocr`` baseline works;
* removed legacy connector names raise a clear error.

Run from the repository root (Python 3.10):

    python scripts/test_vlm_e2e_smoke.py
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

import _tiny_fixture as fx  # noqa: E402  (must come before tinyllava imports)

PROJECT_ROOT = fx.PROJECT_ROOT
sys.path.insert(0, str(PROJECT_ROOT))

from tinyllava.model.connector.ocr_projector import OCRContextConnector  # noqa: E402
from tinyllava.utils.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX  # noqa: E402

GRID = (8, 8)
N_TOKENS = GRID[0] * GRID[1]
OCR_DIM = fx.OCR_EMBED_DIM


def _grad_norm(module):
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total ** 0.5


def make_batch(batch_size=2, seq_len=8):
    g = torch.Generator().manual_seed(0)
    input_ids = torch.randint(2, 120, (batch_size, seq_len), generator=g)
    input_ids[:, 1] = IMAGE_TOKEN_INDEX
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :3] = IGNORE_INDEX
    images = torch.randn(batch_size, 3, 32, 32, generator=g)

    m_max = 3
    ocr_embeds = torch.randn(batch_size, m_max, OCR_DIM, generator=g)
    ocr_embeds = torch.nn.functional.normalize(ocr_embeds, dim=-1)
    boxes = torch.zeros(batch_size, m_max, 4)
    boxes[0] = torch.tensor([
        [0.1, 0.1, 0.4, 0.4],
        [0.5, 0.2, 0.9, 0.5],
        [0.2, 0.6, 0.6, 0.9],
    ])
    boxes[1, 0] = torch.tensor([0.2, 0.2, 0.7, 0.5])
    ocr_conf = torch.rand(batch_size, m_max, 1, generator=g)
    ocr_vis_stats = torch.rand(batch_size, m_max, fx.OCR_VIS_STAT_DIM, generator=g)
    ocr_mask = torch.zeros(batch_size, m_max, dtype=torch.bool)
    ocr_mask[0] = True
    ocr_mask[1, 0] = True
    quality_target = torch.rand(batch_size, m_max, 1, generator=g)
    quality_mask = ocr_mask.clone()
    quality_mask[0, 2] = False  # one box without CER ground truth
    vis_target = torch.rand(batch_size, m_max, 1, generator=g)

    return dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        images=images,
        ocr_embeds=ocr_embeds,
        ocr_boxes=boxes,
        ocr_conf=ocr_conf,
        ocr_vis_stats=ocr_vis_stats,
        ocr_mask=ocr_mask,
        ocr_quality_target=quality_target,
        ocr_quality_mask=quality_mask,
        ocr_vis_target=vis_target,
    )


def _ocr_kwargs(batch, include_targets=False):
    keys = ["ocr_embeds", "ocr_boxes", "ocr_conf", "ocr_vis_stats", "ocr_mask"]
    if include_targets:
        keys += ["ocr_quality_target", "ocr_quality_mask", "ocr_vis_target"]
    return {k: batch[k] for k in keys}


def main():
    torch.manual_seed(0)
    model = fx.build_tiny_model("ocr_context", grid_size=GRID)
    assert isinstance(model.connector, OCRContextConnector), type(model.connector)
    model.train()
    batch = make_batch()

    # --- 1. standard text+image VLM loss (no OCR inputs) -------------------
    out_plain = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        images=batch["images"],
    )
    assert out_plain.loss is not None and torch.isfinite(out_plain.loss)
    assert model.last_ocr_losses == {}
    assert model.last_prune_stats["image_tokens_before"] == 2 * N_TOKENS
    print(f"[1/7] standard VLM loss ................ {out_plain.loss.item():.4f}")

    # --- 2. OCR forward WITHOUT targets: aux loss skipped ------------------
    out_no_target = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        images=batch["images"],
        **_ocr_kwargs(batch),
    )
    assert out_no_target.loss is not None and torch.isfinite(out_no_target.loss)
    assert model.last_ocr_losses == {}, model.last_ocr_losses
    aux = model.connector.last_aux_out
    assert aux["w_ocr"].shape == (2, 3), aux["w_ocr"].shape
    assert aux["w_vis"].shape == (2, 3), aux["w_vis"].shape
    assert aux["ocr_mask"].shape == (2, 3)
    # per-sample valid OCR counts are 3 and 1 -> total 64*2 + 4 = 132
    assert model.last_prune_stats["image_tokens_before"] == 2 * N_TOKENS + 4
    assert model.last_prune_stats["image_tokens_after"] == 2 * N_TOKENS + 4
    stats = model.last_uncertainty_stats
    assert {"w_ocr_mean", "w_vis_mean", "uncertainty_mean"}.issubset(stats), stats
    print(f"[2/7] OCR forward (no targets) ......... {out_no_target.loss.item():.4f}")

    # --- 2b. LM-only loss must not backprop into detached quality heads ----
    model.zero_grad(set_to_none=True)
    out_no_target.loss.backward()
    core = model.connector._connector
    assert core.ocr_quality_head[-1].weight.grad is None, (
        "w_ocr head received gradient from the LM path; detach missing"
    )
    assert core.vis_quality_head[-1].weight.grad is None, (
        "w_vis head received gradient from the LM path; detach missing"
    )
    print("[2b/7] LM-only path leaves quality heads ungraded (detach ok)")

    # --- 3. OCR forward WITH targets: loss == CE + L_quality + L_vis ------
    torch.manual_seed(0)
    model.zero_grad(set_to_none=True)
    out_ce_only = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        images=batch["images"],
        **_ocr_kwargs(batch, include_targets=False),
    )
    torch.manual_seed(0)
    model.zero_grad(set_to_none=True)
    out_fused = model(**{k: v for k, v in batch.items()},
                      prune_ocr_tokens=False)
    losses = model.last_ocr_losses
    assert set(losses) == {"quality", "vis_quality", "total"}, losses
    assert losses["quality"] > 0.0 and losses["vis_quality"] > 0.0, losses
    delta = (out_fused.loss - out_ce_only.loss).item()
    assert abs(delta - losses["total"]) < 1e-3, (delta, losses["total"])

    out_fused.loss.backward()
    connector_grad = _grad_norm(model.connector)
    assert connector_grad > 0, "no gradient reached the OCR connector"
    assert core.ocr_quality_head[-1].weight.grad is not None
    assert core.vis_quality_head[-1].weight.grad is not None
    assert core.alpha.grad is not None
    print(
        f"[3/7] OCR loss w/ aux .................. {out_fused.loss.item():.4f} "
        f"(L_quality={losses['quality']:.4f}, "
        f"L_vis_quality={losses['vis_quality']:.4f})"
    )

    # --- 4. identity connector ignores OCR inputs --------------------------
    identity_model = fx.build_tiny_model("identity", grid_size=GRID)
    identity_model.train()
    out_identity = identity_model(**batch)
    assert out_identity.loss is not None and torch.isfinite(out_identity.loss)
    assert identity_model.last_ocr_losses == {}
    assert not identity_model._supports_ocr()
    out_identity.loss.backward()
    print(f"[4/7] identity connector, OCR ignored . {out_identity.loss.item():.4f}")

    # --- 5. mlp_ocr baseline consumes the same OCR batch -------------------
    mlp_model = fx.build_tiny_model("mlp_ocr", grid_size=GRID)
    mlp_model.train()
    out_mlp = mlp_model(**batch)
    assert out_mlp.loss is not None and torch.isfinite(out_mlp.loss)
    assert mlp_model._supports_ocr()
    assert mlp_model.last_ocr_losses == {}
    assert mlp_model.last_uncertainty_stats["w_ocr_mean"] > 0.0
    out_mlp.loss.backward()
    print(f"[5/7] mlp_ocr baseline forward ......... {out_mlp.loss.item():.4f}")

    # --- 6. legacy 3D connector names fail loudly --------------------------
    for legacy in ("oqpf_gpoe", "mlp_3d"):
        try:
            fx.build_tiny_model(legacy, grid_size=GRID)
            raise AssertionError(f"legacy connector {legacy!r} should have failed")
        except ValueError as exc:
            assert "removed" in str(exc) or "OCR" in str(exc), exc
    print("[6/7] legacy connector names raise explicit error")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel params: {n_params / 1e6:.2f}M | [7/7] SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
