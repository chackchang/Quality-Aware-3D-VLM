"""Merge a Stage-1.5 LoRA adapter and trained connector into a full model.

Expected layout of ``--lora_checkpoint`` (written by ``LoRATrainingRecipe.save``):

* ``adapter_config.json`` + adapter weights at the checkpoint root;
* ``connector/pytorch_model.bin`` containing the jointly trained connector.

The base model is initialized from a merged Stage-1 checkpoint (for example
``checkpoints/qav3d-mixed-ocr-context-3ep-merged``).  The LoRA adapter is loaded
with PEFT, folded into the base LLM weights, then the trained connector is
loaded, and a single ``pytorch_model.bin`` + ``config.json`` + tokenizer are
written for the evaluation/serving scripts.

Usage::

    python scripts/merge_lora_checkpoint.py \
        --base_checkpoint checkpoints/qav3d-mixed-ocr-context-3ep-merged \
        --lora_checkpoint checkpoints/qav3d-sft-lora-ocr-context \
        --output_dir checkpoints/qav3d-sft-lora-ocr-context-merged \
        --dtype bfloat16
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from tinyllava.model.configuration_tinyllava import TinyLlavaConfig  # noqa: E402
from tinyllava.model.modeling_tinyllava import (  # noqa: E402
    TinyLlavaForConditionalGeneration,
)
from tinyllava.training_recipe.base import _load_merged_state_dict  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--base_checkpoint",
        default=None,
        help="Optional merged Stage-1 checkpoint. If omitted, base LLM and "
        "vision tower are loaded from the paths in lora_checkpoint/config.json.",
    )
    p.add_argument("--lora_checkpoint", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bfloat16", "float16", "float32"),
    )
    p.add_argument(
        "--adapter_scope",
        default="auto",
        choices=("auto", "full", "language_model"),
        help="Whether the LoRA adapter wraps the whole TinyLlava model or only "
        "model.language_model (as saved by train_grpo.py). auto detects from "
        "the adapter weight keys.",
    )
    return p.parse_args()


def _detect_adapter_scope(lora_checkpoint: str) -> str:
    candidates = [
        os.path.join(lora_checkpoint, "adapter_model.safetensors"),
        os.path.join(lora_checkpoint, "adapter_model.bin"),
    ]
    for path in candidates:
        if not os.path.isfile(path):
            continue
        if path.endswith(".safetensors"):
            from safetensors import safe_open

            with safe_open(path, framework="pt", device="cpu") as f:
                keys = list(f.keys())
        else:
            keys = list(torch.load(path, map_location="cpu").keys())
        if any(".language_model." in k or k.startswith("base_model.model.language_model.") for k in keys):
            return "full"
        if any(k.startswith("base_model.model.model.") for k in keys):
            return "language_model"
        return "full"
    return "full"


def _load_connector_weights(model, connector_dir):
    from tinyllava.model.connector.base import Connector

    # Base Connector.load_model expects ``pytorch_model.bin`` in the directory,
    # filters the ``_connector`` wrapper prefix and loads into the inner module.
    model.load_connector(pretrained_connector_path=connector_dir)


def main():
    args = parse_args()
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    if not os.path.isfile(os.path.join(args.lora_checkpoint, "adapter_config.json")):
        raise FileNotFoundError(
            f"missing adapter_config.json under {args.lora_checkpoint}"
        )
    connector_dir = os.path.join(args.lora_checkpoint, "connector")
    if not os.path.isfile(os.path.join(connector_dir, "pytorch_model.bin")):
        raise FileNotFoundError(
            f"missing trained connector checkpoint under {connector_dir}"
        )

    if args.base_checkpoint:
        config = TinyLlavaConfig.from_pretrained(args.base_checkpoint)
        model = TinyLlavaForConditionalGeneration(config)
        base_state = _load_merged_state_dict(args.base_checkpoint)
        missing, unexpected = model.load_state_dict(base_state, strict=False)
        print(
            f"loaded base stage-1 weights from {args.base_checkpoint} "
            f"({len(missing)} missing, {len(unexpected)} unexpected keys)"
        )
    else:
        config = TinyLlavaConfig.from_pretrained(args.lora_checkpoint)
        model = TinyLlavaForConditionalGeneration(config)
        if not config.llm_model_name_or_path or not config.vision_model_name_or_path:
            raise ValueError(
                "lora_checkpoint/config.json must record llm_model_name_or_path "
                "and vision_model_name_or_path when --base_checkpoint is omitted"
            )
        model.load_llm(
            model_name_or_path=config.llm_model_name_or_path, torch_dtype=dtype
        )
        model.load_vision_tower(model_name_or_path=config.vision_model_name_or_path)
        model = model.to(dtype=dtype)

    from peft import PeftModel

    scope = args.adapter_scope
    if scope == "auto":
        scope = _detect_adapter_scope(args.lora_checkpoint)
    print(f"loading LoRA adapter from {args.lora_checkpoint} (scope={scope})...")
    if scope == "language_model":
        model.language_model = PeftModel.from_pretrained(
            model.language_model, args.lora_checkpoint, is_trainable=False
        )
        model.language_model = model.language_model.merge_and_unload()
    else:
        model = PeftModel.from_pretrained(
            model, args.lora_checkpoint, is_trainable=False
        )
        model = model.merge_and_unload()
    print("LoRA adapter merged into base LLM weights")

    _load_connector_weights(model, connector_dir)
    model = model.to(dtype=dtype, device="cpu")
    model.eval()

    os.makedirs(args.output_dir, exist_ok=True)
    model.config.use_cache = True
    model.config.save_pretrained(args.output_dir, from_pt=True)
    model.tokenizer.save_pretrained(args.output_dir)
    for extra in ("generation_config.json", "tokenizer_config.json"):
        src = os.path.join(args.lora_checkpoint, extra)
        dst = os.path.join(args.output_dir, extra)
        if os.path.isfile(src) and not os.path.isfile(dst):
            shutil.copy2(src, dst)

    out_path = os.path.join(args.output_dir, "pytorch_model.bin")
    torch.save(model.state_dict(), out_path)
    print(
        f"wrote merged LoRA+connector checkpoint ({args.dtype}) to {out_path} "
        f"({os.path.getsize(out_path) / 1e9:.2f} GB)"
    )


if __name__ == "__main__":
    main()
