"""Merge a stage-1 TinyLLaVA split checkpoint into a single state dict.

``train.py --training_recipe common`` writes ``language_model/``,
``vision_tower/`` and ``connector/`` sub-checkpoints.  The evaluation and
serving scripts expect a single ``pytorch_model.bin`` / ``model.safetensors``
next to ``config.json``.  This utility rebuilds the model from the base LLM
and vision tower plus the trained connector and writes that consolidated
checkpoint.

Usage::

    python scripts/merge_stage1_checkpoint.py \
        --checkpoint_dir checkpoints/qav3d-textvqa-corrupt-3ep \
        --output_dir checkpoints/qav3d-textvqa-corrupt-3ep-merged \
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


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument(
        "--dtype",
        default="bfloat16",
        choices=("bfloat16", "float16", "float32"),
    )
    return p.parse_args()


def main():
    args = parse_args()
    dtype = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }[args.dtype]

    config = TinyLlavaConfig.from_pretrained(args.checkpoint_dir)
    model = TinyLlavaForConditionalGeneration(config)

    llm_path = getattr(config, "llm_model_name_or_path", None)
    vision_path = getattr(config, "vision_model_name_or_path", None)
    if not llm_path or not vision_path:
        raise ValueError(
            "checkpoint config.json must record llm_model_name_or_path and "
            "vision_model_name_or_path"
        )
    model.load_llm(model_name_or_path=llm_path, torch_dtype=dtype)
    model.load_vision_tower(model_name_or_path=vision_path)
    os.makedirs(args.output_dir, exist_ok=True)
    connector_dir = os.path.join(args.checkpoint_dir, "connector")
    if not os.path.isfile(os.path.join(connector_dir, "pytorch_model.bin")):
        raise FileNotFoundError(
            f"missing trained connector checkpoint under {connector_dir}"
        )
    model.load_connector(pretrained_connector_path=connector_dir)
    model.to(dtype=dtype)
    model.eval()

    model.config.use_cache = True
    model.config.save_pretrained(args.output_dir, from_pt=True)
    model.tokenizer.save_pretrained(args.output_dir)
    for extra in ("generation_config.json", "tokenizer_config.json"):
        src = os.path.join(args.checkpoint_dir, extra)
        dst = os.path.join(args.output_dir, extra)
        if os.path.isfile(src) and not os.path.isfile(dst):
            shutil.copy2(src, dst)

    out_path = os.path.join(args.output_dir, "pytorch_model.bin")
    torch.save(model.state_dict(), out_path)
    print(
        f"wrote merged checkpoint ({args.dtype}) to {out_path} "
        f"({os.path.getsize(out_path) / 1e9:.2f} GB)"
    )


if __name__ == "__main__":
    main()
