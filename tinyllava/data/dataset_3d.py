"""3D-aware dataset & collator for TinyLLaVA (ScanQA-style training).

Extends the stock 2D pipeline instead of replacing it:

* :class:`LazySupervised3DDataset` is a drop-in ``LazySupervisedDataset``.
  If a sample has ``"point_feat_path"`` (a ``.pt`` feature bundle produced by
  ``scripts/prepare_scanqa_features.py``) its point tokens are attached;
  otherwise the sample gets **zeroed placeholders + all-False masks**, so pure
  2D image-text data keeps working unchanged.
* :class:`DataCollatorFor3DSupervisedDataset` stacks the 5 point tensors into
  batch tensors. If no sample in a batch carries point data, the keys are
  omitted entirely and the model takes the original 2D path.

Feature bundle format (``torch.save`` of a dict):

    {
        "pt_tokens":      FloatTensor [N, C],     # e.g. C = 1152
        "patch_coords":   LongTensor  [N, 2],     # (row, col) on the token grid
        "token_mask":     BoolTensor  [N],        # valid image tokens
        "token_has_point":BoolTensor  [N],
        "s_P":            FloatTensor [N, 1],     # geometric badness target
    }

The sample JSON field may be a single path (used for every condition) or a
dict ``{"clean": ..., "sparse_50": ..., "hole_cutout": ...}`` selected by
``data_args.point_condition`` (default ``"clean"``).
"""

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch

from .dataset import LazySupervisedDataset, DataCollatorForSupervisedDataset

POINT_KEYS = ("pt_tokens", "patch_coords", "token_mask", "token_has_point", "s_P")


def parse_grid_size(grid_size) -> tuple:
    if isinstance(grid_size, (list, tuple)):
        return int(grid_size[0]), int(grid_size[1])
    text = str(grid_size).lower().replace("x", ",")
    parts = [p for p in text.replace(" ", "").split(",") if p]
    if len(parts) != 2:
        raise ValueError(f"point_grid_size must be 'H,W' or [H, W], got {grid_size!r}")
    return int(parts[0]), int(parts[1])


def load_point_feature_pack(path: str) -> Dict[str, torch.Tensor]:
    """Load and validate a ``.pt`` point feature bundle."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"point feature pack not found: {path}")
    try:
        pack = torch.load(path, map_location="cpu", weights_only=True)
    except TypeError:  # torch < 1.13 has no weights_only
        pack = torch.load(path, map_location="cpu")
    if not isinstance(pack, dict):
        raise ValueError(f"{path}: expected a dict, got {type(pack).__name__}")
    missing = [k for k in POINT_KEYS if k not in pack]
    if missing:
        raise KeyError(f"{path}: missing keys {missing}")

    pt_tokens = torch.as_tensor(pack["pt_tokens"], dtype=torch.float32)
    patch_coords = torch.as_tensor(pack["patch_coords"], dtype=torch.long)
    token_mask = torch.as_tensor(pack["token_mask"], dtype=torch.bool)
    token_has_point = torch.as_tensor(pack["token_has_point"], dtype=torch.bool)
    s_P = torch.as_tensor(pack["s_P"], dtype=torch.float32)

    if pt_tokens.dim() != 2:
        raise ValueError(f"{path}: pt_tokens must be [N, C], got {tuple(pt_tokens.shape)}")
    n = pt_tokens.shape[0]
    if patch_coords.shape != (n, 2):
        raise ValueError(f"{path}: patch_coords must be [{n}, 2]")
    if token_mask.shape != (n,) or token_has_point.shape != (n,):
        raise ValueError(f"{path}: token_mask / token_has_point must be [{n}]")
    if s_P.shape == (n,):
        s_P = s_P.unsqueeze(-1)
    if s_P.shape != (n, 1):
        raise ValueError(f"{path}: s_P must be [{n}] or [{n}, 1]")
    return {
        "pt_tokens": pt_tokens,
        "patch_coords": patch_coords,
        "token_mask": token_mask,
        "token_has_point": token_has_point,
        "s_P": s_P,
    }


class LazySupervised3DDataset(LazySupervisedDataset):
    """Supervised dataset that optionally carries OQPF point features."""

    def __init__(self, data_path: str, tokenizer, data_args):
        super().__init__(data_path=data_path, tokenizer=tokenizer, data_args=data_args)
        self.point_grid_size = parse_grid_size(
            getattr(data_args, "point_grid_size", (24, 24))
        )
        self.point_feature_dim = int(getattr(data_args, "point_feature_dim", 1152))
        self.point_feat_root = getattr(data_args, "point_feat_root", None) or ""
        self.point_condition = getattr(data_args, "point_condition", "clean") or "clean"

    # ------------------------------------------------------------------
    def _resolve_pack_path(self, value) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, dict):
            if self.point_condition not in value:
                raise KeyError(
                    f"point_feat_path has no condition {self.point_condition!r}; "
                    f"available: {sorted(value)}"
                )
            value = value[self.point_condition]
        if not os.path.isabs(value) and self.point_feat_root:
            value = os.path.join(self.point_feat_root, value)
        return value

    def _placeholder(self) -> Dict[str, torch.Tensor]:
        gh, gw = self.point_grid_size
        n = gh * gw
        ys, xs = torch.meshgrid(
            torch.arange(gh), torch.arange(gw), indexing="ij"
        )
        return {
            "pt_tokens": torch.zeros(n, self.point_feature_dim, dtype=torch.float32),
            "patch_coords": torch.stack([ys.flatten(), xs.flatten()], dim=-1).long(),
            "token_mask": torch.ones(n, dtype=torch.bool),
            "token_has_point": torch.zeros(n, dtype=torch.bool),
            "s_P": torch.zeros(n, 1, dtype=torch.float32),
        }

    def __getitem__(self, i) -> Dict[str, torch.Tensor]:
        data_dict = super().__getitem__(i)
        sources = self.list_data_dict[i]
        path = self._resolve_pack_path(sources.get("point_feat_path"))
        has_point_data = path is not None
        if has_point_data:
            pack = load_point_feature_pack(path)
            expected_n = self.point_grid_size[0] * self.point_grid_size[1]
            if pack["pt_tokens"].shape[0] != expected_n:
                raise ValueError(
                    f"{path}: {pack['pt_tokens'].shape[0]} tokens but the model grid "
                    f"{self.point_grid_size} needs {expected_n}"
                )
            if pack["pt_tokens"].shape[1] != self.point_feature_dim:
                raise ValueError(
                    f"{path}: pt_tokens dim {pack['pt_tokens'].shape[1]} != "
                    f"point_feature_dim {self.point_feature_dim}"
                )
        else:
            pack = self._placeholder()
        data_dict.update(pack)
        data_dict["_has_point_data"] = has_point_data
        return data_dict


@dataclass
class DataCollatorFor3DSupervisedDataset(DataCollatorForSupervisedDataset):
    """Collator that stacks the optional OQPF tensors into a batch."""

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        has_flags = [inst.pop("_has_point_data", False) for inst in instances]
        batch = super().__call__(instances)
        if any(has_flags):
            for key in POINT_KEYS:
                batch[key] = torch.stack([inst[key] for inst in instances], dim=0)
        return batch


def make_supervised_3d_data_module(tokenizer, data_args) -> Dict:
    """Make the 3D dataset and collator for supervised fine-tuning."""
    train_dataset = LazySupervised3DDataset(
        tokenizer=tokenizer, data_path=data_args.data_path, data_args=data_args
    )
    data_collator = DataCollatorFor3DSupervisedDataset(tokenizer=tokenizer)
    return dict(
        train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator
    )