"""Shared test fixture: a tiny, offline TinyLLaVA model factory.

Used by ``test_train_eval_smoke.py``. Importing this module

* stubs ``deepspeed`` / ``peft`` when they are not installed (TinyLLaVA's
  ``utils`` imports them eagerly),
* replaces ``AutoConfig`` / ``AutoTokenizer`` / ``VisionTowerFactory`` with
  tiny offline implementations,
* exposes :func:`build_tiny_model`.

Nothing here touches the Hub or real weights.
"""

import importlib.machinery
import sys
import types
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _stub_package(names):
    for name in names:
        if name in sys.modules:
            continue
        mod = types.ModuleType(name)
        mod.__path__ = []
        mod.__spec__ = importlib.machinery.ModuleSpec(name, None, is_package=True)
        sys.modules[name] = mod
    return sys.modules[names[-1]]


try:  # pragma: no cover - environment dependent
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

try:  # pragma: no cover - environment dependent
    import peft  # noqa: F401
except Exception:
    _stub_package(["peft", "peft.tuners", "peft.tuners.lora"])

    class _LoraLayer:
        pass

    class _TaskType:
        CAUSAL_LM = "CAUSAL_LM"

    class _LoraConfig:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class _PeftModel:
        pass

    def _prepare_model_for_kbit_training(model, *args, **kwargs):
        return model

    def _get_peft_model(model, *args, **kwargs):
        return model

    _peft = sys.modules["peft"]
    _peft.tuners = sys.modules["peft.tuners"]
    _peft.LoraConfig = _LoraConfig
    _peft.LoraLayer = _LoraLayer
    _peft.TaskType = _TaskType
    _peft.PeftModel = _PeftModel
    _peft.prepare_model_for_kbit_training = _prepare_model_for_kbit_training
    _peft.get_peft_model = _get_peft_model
    sys.modules["peft.tuners.lora"].LoraLayer = _LoraLayer


import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from transformers import Qwen2Config  # noqa: E402

import tinyllava.model.configuration_tinyllava as _cfg_mod  # noqa: E402
import tinyllava.model.llm.qwen2 as _qwen2_mod  # noqa: E402
import tinyllava.model.modeling_tinyllava as _modeling  # noqa: E402

HIDDEN_SIZE = 64
VISION_GRID = (8, 8)
# OCR text vectors live in the native LLM embedding space (Qwen embed_tokens).
OCR_EMBED_DIM = HIDDEN_SIZE
OCR_VIS_STAT_DIM = 2
MAX_LEN = 640

TEXT_CONFIG_KWARGS = dict(
    vocab_size=128,
    hidden_size=HIDDEN_SIZE,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=MAX_LEN,
)


class _FakeAutoConfig:
    kwargs = TEXT_CONFIG_KWARGS

    @staticmethod
    def from_pretrained(*args, **kw):
        return Qwen2Config(**dict(_FakeAutoConfig.kwargs))


# Characters used by the dummy tokenizer; ids stay < vocab_size (128).
_ALPHABET = (
    " abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
    ".,?!:;'-_/<>|()[]\"\n"
)
_CHAR_TO_ID = {ch: i + 2 for i, ch in enumerate(_ALPHABET)}
_ID_TO_CHAR = {i: ch for ch, i in _CHAR_TO_ID.items()}


class _CharTokenizer:
    """Deterministic character-level tokenizer.

    Character tokenization is additive, which keeps TinyLLaVA's template label
    arithmetic (`_make_masks`) exact, so training produces real supervision.
    """

    pad_token = "<pad>"
    unk_token = "<unk>"
    eos_token = "<eos>"
    pad_token_id = 0
    eos_token_id = 1
    bos_token_id = None
    unk_token_id = 2

    def __init__(self, model_max_length=MAX_LEN):
        self.model_max_length = model_max_length

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls(model_max_length=kwargs.get("model_max_length", MAX_LEN))

    def encode(self, text, add_special_tokens=False, **kwargs):
        return [_CHAR_TO_ID.get(ch, self.unk_token_id) for ch in str(text)]

    def __call__(self, text, **kwargs):
        return types.SimpleNamespace(input_ids=self.encode(text))

    def decode(self, ids, skip_special_tokens=False, **kwargs):
        chars = []
        for i in ids:
            i = int(i)
            if i < 2:
                continue
            chars.append(_ID_TO_CHAR.get(i, ""))
        return "".join(chars)

    def batch_decode(self, sequences, **kwargs):
        return [self.decode(s, **kwargs) for s in sequences]

    def save_pretrained(self, *args, **kwargs):
        return None


class _DummyImageProcessor:
    crop_size = {"height": 32, "width": 32}
    size = {"height": 32, "width": 32}
    do_center_crop = False
    image_mean = [0.5, 0.5, 0.5]

    def __call__(self, image, return_tensors="pt"):
        import numpy as np
        import torch.nn.functional as F

        x = torch.from_numpy(np.asarray(image, dtype=np.float32)).permute(2, 0, 1)
        x = x / 255.0
        if x.shape[-2:] != (32, 32):
            x = F.interpolate(x.unsqueeze(0), size=(32, 32), mode="bilinear")[0]
        return {"pixel_values": x.unsqueeze(0)}


class _TinyDummyVisionTower(nn.Module):
    num_tokens = 16

    def __init__(self, vision_config):
        super().__init__()
        hidden = getattr(vision_config, "hidden_size", HIDDEN_SIZE)
        self.proj = nn.Linear(3, hidden)
        self.token_bias = nn.Parameter(torch.zeros(type(self).num_tokens, hidden))
        self._image_processor = _DummyImageProcessor()

    def forward(self, images, **kwargs):
        pooled = images.mean(dim=(2, 3))
        return self.proj(pooled).unsqueeze(1) + self.token_bias.unsqueeze(0)


def install(grid_tokens=64):
    _TinyDummyVisionTower.num_tokens = int(grid_tokens)
    _cfg_mod.AutoConfig = _FakeAutoConfig
    _qwen2_mod.AutoTokenizer = _CharTokenizer
    _modeling.VisionTowerFactory = lambda _name: _TinyDummyVisionTower


def build_tiny_model(
    connector_type="ocr_context",
    grid_size=VISION_GRID,
    ocr_embed_dim=OCR_EMBED_DIM,
    ocr_vis_stat_dim=OCR_VIS_STAT_DIM,
    ocr_hidden=16,
    ocr_num_heads=4,
    **config_extra,
):
    install(grid_tokens=grid_size[0] * grid_size[1])
    config = _cfg_mod.TinyLlavaConfig(
        llm_model_name_or_path="qwen2",
        vision_model_name_or_path="dummy-vision",
        connector_type=connector_type,
        tokenizer_model_max_length=MAX_LEN,
        use_cache=False,
        ocr_embed_dim=ocr_embed_dim,
        ocr_vis_stat_dim=ocr_vis_stat_dim,
        ocr_hidden_dim=ocr_hidden,
        ocr_num_heads=ocr_num_heads,
        ocr_grid_size=tuple(grid_size),
        **config_extra,
    )
    return _modeling.TinyLlavaForConditionalGeneration(config)