"""End-to-end smoke test for the quality-aware 3D-VLM forward pass.

Builds a *tiny*, randomly initialized ``TinyLlavaForConditionalGeneration``
(a 2-layer Qwen2 language model + a dummy vision tower) with
``connector_type="oqpf_gpoe"``, then runs the full multimodal ``forward`` on
synthetic images, point tokens, point-quality targets and text labels.

Nothing is downloaded from the Hugging Face Hub: the tokenizer, vision tower
and (Auto)Config lookup are replaced with in-file stubs. Optional training-only
dependencies (``deepspeed`` / ``peft``) are stubbed when not installed, since
the library imports them at module import time.

Run from the repository root:

    python scripts/test_vlm_e2e_smoke.py

Exit code 0 means: standard VLM loss works, the OQPF auxiliary loss is added
exactly, and ``loss.backward()`` reaches the connector and the vision tower.
"""

import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn

# ---------------------------------------------------------------------------
# 1. Stub optional training-only deps so `tinyllava.utils` can be imported.
# ---------------------------------------------------------------------------


def _stub_package(names):
    for name in names:
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        mod.__path__ = []
        # transformers probes optional deps with importlib.util.find_spec,
        # which raises ValueError for a module whose __spec__ is None.
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        sys.modules[name] = mod
    return sys.modules[names[-1]]


try:  # pragma: no cover - depends on the local environment
    import deepspeed  # noqa: F401
except Exception:
    _stub_package(
        [
            "deepspeed",
            "deepspeed.zero",
            "deepspeed.runtime",
            "deepspeed.runtime.zero",
            "deepspeed.runtime.zero.partition_parameters",
        ]
    )

    class _ZeroParamStatus:
        NOT_AVAILABLE = 0
        AVAILABLE = 1
        INFLIGHT = 2

    sys.modules["deepspeed.runtime.zero.partition_parameters"].ZeroParamStatus = (
        _ZeroParamStatus
    )
    sys.modules["deepspeed"].zero = sys.modules["deepspeed.zero"]

try:  # pragma: no cover - depends on the local environment
    import peft  # noqa: F401
except Exception:
    _stub_package(["peft", "peft.tuners", "peft.tuners.lora"])

    class _LoraLayer:
        pass

    sys.modules["peft.tuners.lora"].LoraLayer = _LoraLayer
    sys.modules["peft"].tuners = sys.modules["peft.tuners"]

from transformers import Qwen2Config  # noqa: E402

import tinyllava.model.configuration_tinyllava as _cfg_mod  # noqa: E402
import tinyllava.model.llm.qwen2 as _qwen2_mod  # noqa: E402
import tinyllava.model.modeling_tinyllava as _modeling  # noqa: E402
from tinyllava.model.connector.oqpf_projector import (  # noqa: E402
    OQPFQualityConnector,
)
from tinyllava.utils.constants import IGNORE_INDEX, IMAGE_TOKEN_INDEX  # noqa: E402

# ---------------------------------------------------------------------------
# 2. Tiny-model stubs: config lookup, tokenizer, vision tower.
# ---------------------------------------------------------------------------

HIDDEN_SIZE = 64
NUM_IMAGE_TOKENS = 16
GRID = (4, 4)
POINT_DIM = 24

TEXT_CONFIG_KWARGS = dict(
    vocab_size=128,
    hidden_size=HIDDEN_SIZE,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=128,
)


class _FakeAutoConfig:
    """Return a tiny Qwen2Config for any HF name, with no network access."""

    @staticmethod
    def from_pretrained(*args, **kwargs):
        return Qwen2Config(**TEXT_CONFIG_KWARGS)


class _DummyTokenizer:
    pad_token = "<pad>"
    unk_token = "<unk>"
    eos_token = "<eos>"
    pad_token_id = 0
    eos_token_id = 1

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()


class _TinyDummyVisionTower(nn.Module):
    """Project each image to NUM_IMAGE_TOKENS tokens of HIDDEN_SIZE dims."""

    def __init__(self, vision_config):
        super().__init__()
        hidden = getattr(vision_config, "hidden_size", HIDDEN_SIZE)
        self.proj = nn.Linear(3, hidden)
        self.token_bias = nn.Parameter(torch.zeros(NUM_IMAGE_TOKENS, hidden))

    def forward(self, images, **kwargs):
        pooled = images.mean(dim=(2, 3))  # [B, 3]
        out = self.proj(pooled).unsqueeze(1)  # [B, 1, H]
        return out + self.token_bias.unsqueeze(0)  # [B, N, H]


_cfg_mod.AutoConfig = _FakeAutoConfig
_qwen2_mod.AutoTokenizer = _DummyTokenizer
_modeling.VisionTowerFactory = lambda _name: _TinyDummyVisionTower


def build_model(connector_type="oqpf_gpoe"):
    config = _cfg_mod.TinyLlavaConfig(
        llm_model_name_or_path="qwen2",
        vision_model_name_or_path="dummy-vision",
        connector_type=connector_type,
        tokenizer_model_max_length=64,
        use_cache=False,
        point_hidden_size=POINT_DIM,
        oqpf_hidden_dim=32,
        oqpf_latent_dim=16,
        oqpf_grid_size=GRID,
    )
    return _modeling.TinyLlavaForConditionalGeneration(config)


# ---------------------------------------------------------------------------
# 3. Synthetic batch.
# ---------------------------------------------------------------------------


def make_batch(batch_size=2, seq_len=10):
    g = torch.Generator().manual_seed(0)
    input_ids = torch.randint(2, 120, (batch_size, seq_len), generator=g)
    input_ids[:, 1] = IMAGE_TOKEN_INDEX
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :3] = IGNORE_INDEX

    images = torch.randn(batch_size, 3, 32, 32, generator=g)

    n = NUM_IMAGE_TOKENS
    pt_tokens = torch.randn(batch_size, n, POINT_DIM, generator=g)
    ys, xs = torch.meshgrid(
        torch.arange(GRID[0]), torch.arange(GRID[1]), indexing="ij"
    )
    patch_coords = (
        torch.stack([ys.flatten(), xs.flatten()], dim=-1)
        .unsqueeze(0)
        .expand(batch_size, -1, -1)
        .contiguous()
    )
    token_mask = torch.ones(batch_size, n, dtype=torch.bool)
    token_has_point = torch.zeros(batch_size, n, dtype=torch.bool)
    token_has_point[:, ::2] = True
    s_P = torch.rand(batch_size, n, 1, generator=g)

    return dict(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        images=images,
        pt_tokens=pt_tokens,
        patch_coords=patch_coords,
        token_mask=token_mask,
        token_has_point=token_has_point,
        s_P=s_P,
    )


def _grad_norm(module):
    total = 0.0
    for p in module.parameters():
        if p.grad is not None:
            total += float(p.grad.detach().pow(2).sum())
    return total ** 0.5


def main():
    torch.manual_seed(0)
    model = build_model("oqpf_gpoe")
    assert isinstance(model.connector, OQPFQualityConnector), type(model.connector)
    model.train()

    batch = make_batch()

    # --- 3a. standard text+image VLM loss (no 3D inputs) -------------------
    out_plain_vlm = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        images=batch["images"],
    )
    assert out_plain_vlm.loss is not None, "standard VLM forward returned no loss"
    assert torch.isfinite(out_plain_vlm.loss), out_plain_vlm.loss
    print(f"[1/4] standard VLM loss ............ {out_plain_vlm.loss.item():.4f}")

    # --- 3b. fused forward WITHOUT s_P: aux loss must be skipped ----------
    out_no_target = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        images=batch["images"],
        pt_tokens=batch["pt_tokens"],
        patch_coords=batch["patch_coords"],
        token_mask=batch["token_mask"],
        token_has_point=batch["token_has_point"],
    )
    assert out_no_target.loss is not None
    assert model.last_oqpf_losses == {}, model.last_oqpf_losses
    print(f"[2/4] fused VLM loss (no s_P) ...... {out_no_target.loss.item():.4f}")

    # --- 3c. fused forward WITH s_P: loss == CE + aux, then backward ------
    torch.manual_seed(0)
    out_ce_only = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        images=batch["images"],
        pt_tokens=batch["pt_tokens"],
        patch_coords=batch["patch_coords"],
        token_mask=batch["token_mask"],
        token_has_point=batch["token_has_point"],
    )
    torch.manual_seed(0)
    model.zero_grad(set_to_none=True)
    out_fused = model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        images=batch["images"],
        pt_tokens=batch["pt_tokens"],
        patch_coords=batch["patch_coords"],
        token_mask=batch["token_mask"],
        token_has_point=batch["token_has_point"],
        s_P=batch["s_P"],
    )
    losses = model.last_oqpf_losses
    assert set(losses) == {"quality", "align", "kl", "total"}, losses
    assert losses["total"] > 0.0, losses
    delta = (out_fused.loss - out_ce_only.loss).item()
    assert abs(delta - losses["total"]) < 1e-3, (delta, losses["total"])

    aux = model.connector.last_aux_out
    assert aux["s_hat"].shape == (2, NUM_IMAGE_TOKENS, 1), aux["s_hat"].shape
    assert aux["has_point"].any()

    out_fused.loss.backward()
    connector_grad = _grad_norm(model.connector)
    vision_grad = _grad_norm(model.vision_tower)
    assert connector_grad > 0, "no gradient reached the OQPF connector"
    assert vision_grad > 0, "no gradient reached the vision tower"
    assert model.connector.priv_gate_rgb[-1].weight.grad is not None
    assert model.connector.vae.point.var_scale.grad is not None
    print(
        f"[3/4] fused loss w/ aux ............ {out_fused.loss.item():.4f} "
        f"(L_quality={losses['quality']:.4f}, L_align={losses['align']:.4f}, "
        f"L_kl={losses['kl']:.4f})"
    )
    print(
        f"      backward ok: |g_connector|={connector_grad:.3e}, "
        f"|g_vision|={vision_grad:.3e}"
    )

    # --- 3d. non-OQPF connector: 3D inputs are ignored (backward compat) --
    identity_model = build_model("identity")
    identity_model.train()
    out_identity = identity_model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        images=batch["images"],
        pt_tokens=batch["pt_tokens"],
        s_P=batch["s_P"],
    )
    assert out_identity.loss is not None
    assert identity_model.last_oqpf_losses == {}
    out_identity.loss.backward()
    print(f"[4/4] identity connector, 3D ignored  {out_identity.loss.item():.4f}")

    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nModel params: {n_params / 1e6:.2f}M | SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
