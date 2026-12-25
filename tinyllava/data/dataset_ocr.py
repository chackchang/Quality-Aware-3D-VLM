"""OCR-aware dataset & collator for TinyLLaVA (ScanQA-style training).

Extends the stock 2D pipeline instead of replacing it:

* :class:`LazySupervisedOCRDDataset` is a drop-in ``LazySupervisedDataset``.
  If a sample has ``"ocr_feat_path"`` (a ``.pt`` bundle produced by
  ``scripts/prepare_ocr_features.py``) its OCR region features are attached;
  otherwise it gets **M=0 empty tensors**, so pure 2D image-text data and
  images with no OCR boxes keep working unchanged.
* :class:`DataCollatorForOCRSVDDataset` pads variable-length OCR boxes to the
  batch maximum ``M_max`` (including ``M_max == 0``) and builds the validity
  masks used by the model.

Feature bundle format (``torch.save`` of a dict):

    {
        "ocr_embeds":         FloatTensor [M, 2048],  # frozen Qwen embed_tokens mean-pool
        "ocr_boxes_px":       FloatTensor [M, 4],     # original pixel xyxy
        "ocr_img_size":       LongTensor  [2],        # (H, W) of the image
        "ocr_conf":           FloatTensor [M, 1],     # PaddleOCR confidence
        "ocr_vis_stats":      FloatTensor [M, 2],     # [h_norm, lap_norm]
        "ocr_quality_target": FloatTensor [M, 1],     # s_ocr = 1 - CER
        "ocr_quality_mask":   BoolTensor  [M],        # CER label available
        "ocr_vis_target":     FloatTensor [M, 1],     # self-sup s_vis
        "ocr_transform_meta": dict,                   # aspect/canvas metadata
    }

Boxes are stored in original pixel coordinates and transformed at
``__getitem__`` time with the exact same ``image_processor`` /
``image_aspect_ratio`` used to preprocess the image, keeping OCR boxes aligned
with the CLIP patch grid.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Sequence

import torch

from .dataset import LazySupervisedDataset, DataCollatorForSupervisedDataset
from oqpf.ocr_features import (
    OCR_CONDITIONS,
    boxes_to_canvas,
    image_geometry,
)

RAW_OCR_KEYS = (
    "ocr_embeds",
    "ocr_boxes_px",
    "ocr_img_size",
    "ocr_conf",
    "ocr_vis_stats",
    "ocr_quality_target",
    "ocr_quality_mask",
    "ocr_vis_target",
)

OCR_KEYS = (
    "ocr_embeds",
    "ocr_boxes",
    "ocr_conf",
    "ocr_vis_stats",
    "ocr_mask",
    "ocr_quality_target",
    "ocr_quality_mask",
    "ocr_vis_target",
)

OCR_FLOAT_KEYS = (
    "ocr_embeds",
    "ocr_boxes",
    "ocr_conf",
    "ocr_vis_stats",
    "ocr_quality_target",
    "ocr_vis_target",
)


def load_ocr_feature_pack(path: str) -> Dict:
    """Load and validate an OCR feature bundle (``M=0`` packs are valid)."""
    if not os.path.isfile(path):
        raise FileNotFoundError(f"OCR feature pack not found: {path}")
    try:
        pack = torch.load(path, map_location="cpu", weights_only=True)
    except (TypeError, RuntimeError):  # torch < 1.13 / weights_only quirks
        pack = torch.load(path, map_location="cpu")
    if not isinstance(pack, dict):
        raise ValueError(f"{path}: expected a dict, got {type(pack).__name__}")
    missing = [k for k in RAW_OCR_KEYS if k not in pack]
    if missing:
        raise KeyError(f"{path}: missing keys {missing}")

    embeds = torch.as_tensor(pack["ocr_embeds"], dtype=torch.float32)
    boxes_px = torch.as_tensor(pack["ocr_boxes_px"], dtype=torch.float32)
    img_size = torch.as_tensor(pack["ocr_img_size"], dtype=torch.long)
    conf = torch.as_tensor(pack["ocr_conf"], dtype=torch.float32)
    vis_stats = torch.as_tensor(pack["ocr_vis_stats"], dtype=torch.float32)
    q_target = torch.as_tensor(pack["ocr_quality_target"], dtype=torch.float32)
    q_mask = torch.as_tensor(pack["ocr_quality_mask"], dtype=torch.bool)
    vis_target = torch.as_tensor(pack["ocr_vis_target"], dtype=torch.float32)

    if embeds.dim() != 2:
        raise ValueError(f"{path}: ocr_embeds must be [M, C], got {tuple(embeds.shape)}")
    m = embeds.shape[0]
    if boxes_px.shape != (m, 4):
        raise ValueError(f"{path}: ocr_boxes_px must be [{m}, 4], got {tuple(boxes_px.shape)}")
    if img_size.shape != (2,):
        raise ValueError(f"{path}: ocr_img_size must be [2], got {tuple(img_size.shape)}")
    if conf.shape == (m,):
        conf = conf.unsqueeze(-1)
    if conf.shape != (m, 1):
        raise ValueError(f"{path}: ocr_conf must be [{m}] or [{m}, 1]")
    if vis_stats.dim() != 2 or vis_stats.shape[0] != m:
        raise ValueError(f"{path}: ocr_vis_stats must be [{m}, C], got {tuple(vis_stats.shape)}")
    if q_target.shape == (m,):
        q_target = q_target.unsqueeze(-1)
    if q_target.shape != (m, 1):
        raise ValueError(f"{path}: ocr_quality_target must be [{m}] or [{m}, 1]")
    if q_mask.shape != (m,):
        raise ValueError(f"{path}: ocr_quality_mask must be [{m}], got {tuple(q_mask.shape)}")
    if vis_target.shape == (m,):
        vis_target = vis_target.unsqueeze(-1)
    if vis_target.shape != (m, 1):
        raise ValueError(f"{path}: ocr_vis_target must be [{m}] or [{m}, 1]")

    return {
        "ocr_embeds": embeds,
        "ocr_boxes_px": boxes_px,
        "ocr_img_size": img_size,
        "ocr_conf": conf,
        "ocr_vis_stats": vis_stats,
        "ocr_quality_target": q_target,
        "ocr_quality_mask": q_mask,
        "ocr_vis_target": vis_target,
        "ocr_transform_meta": pack.get("ocr_transform_meta"),
    }


class LazySupervisedOCRDDataset(LazySupervisedDataset):
    """Supervised dataset that optionally carries OCR region features."""

    def __init__(self, data_path: str, tokenizer, data_args):
        super().__init__(data_path=data_path, tokenizer=tokenizer, data_args=data_args)
        self.ocr_embed_dim = int(getattr(data_args, "ocr_embed_dim", 2048))
        self.ocr_vis_stat_dim = int(getattr(data_args, "ocr_vis_stat_dim", 2))
        self.ocr_feat_root = getattr(data_args, "ocr_feat_root", None) or ""
        self.ocr_condition = getattr(data_args, "ocr_condition", "clean") or "clean"
        if self.ocr_condition not in OCR_CONDITIONS:
            raise ValueError(
                f"unknown ocr_condition={self.ocr_condition!r}; "
                f"expected one of {OCR_CONDITIONS}"
            )

    # ------------------------------------------------------------------
    def _resolve_pack_path(self, value) -> Optional[str]:
        if value is None:
            return None
        if isinstance(value, dict):
            if self.ocr_condition not in value:
                raise KeyError(
                    f"ocr_feat_path has no condition {self.ocr_condition!r}; "
                    f"available: {sorted(value)}"
                )
            value = value[self.ocr_condition]
        if not os.path.isabs(value) and self.ocr_feat_root:
            value = os.path.join(self.ocr_feat_root, value)
        return value

    def _empty_ocr_fields(self) -> Dict[str, torch.Tensor]:
        return {
            "ocr_embeds": torch.zeros((0, self.ocr_embed_dim), dtype=torch.float32),
            "ocr_boxes": torch.zeros((0, 4), dtype=torch.float32),
            "ocr_conf": torch.zeros((0, 1), dtype=torch.float32),
            "ocr_vis_stats": torch.zeros((0, self.ocr_vis_stat_dim), dtype=torch.float32),
            "ocr_mask": torch.zeros((0,), dtype=torch.bool),
            "ocr_quality_target": torch.zeros((0, 1), dtype=torch.float32),
            "ocr_quality_mask": torch.zeros((0,), dtype=torch.bool),
            "ocr_vis_target": torch.zeros((0, 1), dtype=torch.float32),
        }

    def get_ocr_fields(self, i: int) -> Dict[str, torch.Tensor]:
        """Load raw OCR pack for sample ``i`` and align boxes to the CLIP canvas."""
        sources = self.list_data_dict[i]
        path = self._resolve_pack_path(sources.get("ocr_feat_path"))
        if path is None:
            return self._empty_ocr_fields()
        pack = load_ocr_feature_pack(path)
        m = pack["ocr_embeds"].shape[0]
        if pack["ocr_embeds"].shape[1] != self.ocr_embed_dim:
            raise ValueError(
                f"{path}: ocr_embeds dim {pack['ocr_embeds'].shape[1]} != "
                f"ocr_embed_dim {self.ocr_embed_dim}"
            )
        if pack["ocr_vis_stats"].shape[1] != self.ocr_vis_stat_dim:
            raise ValueError(
                f"{path}: ocr_vis_stats dim {pack['ocr_vis_stats'].shape[1]} != "
                f"ocr_vis_stat_dim {self.ocr_vis_stat_dim}"
            )

        if m == 0:
            fields = self._empty_ocr_fields()
        else:
            processor = getattr(self.data_args, "image_processor", None)
            if processor is None:
                raise RuntimeError(
                    "data_args.image_processor is required to align OCR boxes "
                    "with the CLIP input canvas"
                )
            aspect = getattr(self.data_args, "image_aspect_ratio", "square")
            if aspect == "anyres":
                raise NotImplementedError(
                    "image_aspect_ratio='anyres' is not supported for OCR context"
                )
            # ocr_img_size is stored as (H, W) in torch/numpy image order.
            img_h, img_w = int(pack["ocr_img_size"][0]), int(pack["ocr_img_size"][1])
            orig_size = (img_w, img_h)

            meta = pack.get("ocr_transform_meta")
            if meta:
                if meta.get("aspect_ratio") != aspect:
                    raise ValueError(
                        f"{path}: OCR pack was prepared with image_aspect_ratio="
                        f"{meta.get('aspect_ratio')!r} but the dataset uses {aspect!r}; "
                        "regenerate the features or use the matching aspect ratio."
                    )
                geom = image_geometry(orig_size, processor, aspect)
                if (
                    int(meta.get("canvas_h", -1)) != int(round(geom["canvas_h"]))
                    or int(meta.get("canvas_w", -1)) != int(round(geom["canvas_w"]))
                ):
                    raise ValueError(
                        f"{path}: OCR pack canvas {meta.get('canvas_w')}x"
                        f"{meta.get('canvas_h')} does not match the active image "
                        f"processor canvas {int(round(geom['canvas_w']))}x"
                        f"{int(round(geom['canvas_h']))}; regenerate features."
                    )

            boxes_norm, valid = boxes_to_canvas(
                pack["ocr_boxes_px"], orig_size, processor, aspect
            )
            fields = {
                "ocr_embeds": pack["ocr_embeds"],
                "ocr_boxes": boxes_norm,
                "ocr_conf": pack["ocr_conf"].clamp(0.0, 1.0),
                "ocr_vis_stats": pack["ocr_vis_stats"],
                "ocr_mask": valid,
                "ocr_quality_target": pack["ocr_quality_target"].clamp(0.0, 1.0),
                "ocr_quality_mask": pack["ocr_quality_mask"].bool() & valid,
                "ocr_vis_target": pack["ocr_vis_target"].clamp(0.0, 1.0),
            }
        return fields

    def __getitem__(self, i) -> Dict:
        data_dict = super().__getitem__(i)
        data_dict.update(self.get_ocr_fields(i))
        return data_dict


@dataclass
class DataCollatorForOCRSVDDataset(DataCollatorForSupervisedDataset):
    """Collator that pads variable-length OCR tensors to the batch ``M_max``."""

    def __call__(self, instances: Sequence[Dict]) -> Dict[str, torch.Tensor]:
        batch = super().__call__(instances)
        if not any("ocr_embeds" in inst for inst in instances):
            return batch

        b = len(instances)
        lengths = [int(inst["ocr_embeds"].shape[0]) for inst in instances]
        m_max = max(lengths) if lengths else 0

        for key in OCR_FLOAT_KEYS:
            sample = instances[0][key]
            rest = sample.shape[1:]
            padded = torch.zeros((b, m_max, *rest), dtype=sample.dtype)
            for i, inst in enumerate(instances):
                t = inst[key]
                mi = int(t.shape[0])
                if mi > 0:
                    padded[i, :mi] = t
            batch[key] = padded

        mask = torch.zeros((b, m_max), dtype=torch.bool)
        quality_mask = torch.zeros((b, m_max), dtype=torch.bool)
        for i, inst in enumerate(instances):
            valid = inst["ocr_mask"].to(torch.bool)
            mi = int(valid.shape[0])
            if mi > 0:
                mask[i, :mi] = valid
                quality_mask[i, :mi] = (
                    inst["ocr_quality_mask"].to(torch.bool) & valid
                )
        batch["ocr_mask"] = mask
        batch["ocr_quality_mask"] = quality_mask
        return batch


def make_supervised_ocr_data_module(tokenizer, data_args) -> Dict:
    """Make the OCR dataset and collator for supervised fine-tuning."""
    train_dataset = LazySupervisedOCRDDataset(
        tokenizer=tokenizer, data_path=data_args.data_path, data_args=data_args
    )
    data_collator = DataCollatorForOCRSVDDataset(tokenizer=tokenizer)
    return dict(
        train_dataset=train_dataset, eval_dataset=None, data_collator=data_collator
    )
