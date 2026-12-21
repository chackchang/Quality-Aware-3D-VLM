"""Geometry and local-clarity utilities for OCR region features.

The helpers here keep OCR boxes geometrically aligned with the exact image
transform applied before the frozen CLIP vision tower.  Supported
``image_aspect_ratio`` modes are:

* ``"square"`` – the HuggingFace processor behaviour (resize the shortest
  edge, then optional centre crop to ``crop_size``);
* ``"pad"`` – pad the image to a square with the processor mean colour, then
  resize/crop like the processor.

``"anyres"`` (multi-patch) is intentionally rejected with
:class:`NotImplementedError` because the OCR context module assumes one patch
grid of ``grid_h * grid_w`` visual tokens.

All box coordinates in this module are ``xyxy`` and every function documents
whether it expects pixel coordinates or normalized ``[0, 1]`` canvas
coordinates.
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

SUPPORTED_ASPECT_RATIOS = ("square", "pad")
OCR_CONDITIONS = ("clean", "ocr_drop_50", "ocr_corrupt_50", "empty")
VIS_LAPLACIAN_REF = 500.0


def _canvas_size(processor) -> Tuple[int, int, Dict, Dict]:
    size = getattr(processor, "size", None) or {}
    crop = getattr(processor, "crop_size", None) or {}
    if isinstance(crop, dict) and "height" in crop and "width" in crop:
        canvas_h, canvas_w = int(crop["height"]), int(crop["width"])
    elif isinstance(size, dict) and "height" in size and "width" in size:
        canvas_h, canvas_w = int(size["height"]), int(size["width"])
    elif isinstance(size, dict) and "shortest_edge" in size:
        canvas_h = canvas_w = int(size["shortest_edge"])
    else:
        raise ValueError(
            "image processor exposes neither crop_size nor size; cannot map OCR boxes"
        )
    return canvas_h, canvas_w, size, crop


def image_geometry(
    orig_size: Sequence[int],
    processor,
    image_aspect_ratio: str = "square",
) -> Dict[str, float]:
    """Return the affine box transform used for the CLIP input canvas.

    ``orig_size`` is ``(width, height)`` in PIL order.  The returned mapping is

        X = (x + ox) * sx - cx
        Y = (y + oy) * sy - cy

    followed by normalization by ``canvas_w`` / ``canvas_h``.
    """
    if image_aspect_ratio == "anyres":
        raise NotImplementedError(
            "image_aspect_ratio='anyres' is not supported with OCR context: "
            "it produces multiple patch blocks while the OCR module expects a "
            "single 24x24 (or configured) CLIP patch grid. Use 'square' or 'pad'."
        )
    if image_aspect_ratio not in SUPPORTED_ASPECT_RATIOS:
        raise ValueError(
            f"unsupported image_aspect_ratio={image_aspect_ratio!r}; "
            f"expected one of {SUPPORTED_ASPECT_RATIOS}"
        )

    width, height = float(orig_size[0]), float(orig_size[1])
    canvas_h, canvas_w, size, crop = _canvas_size(processor)
    do_center_crop = bool(getattr(processor, "do_center_crop", False))

    if image_aspect_ratio == "pad":
        side = max(width, height)
        # Match ImagePreprocess.expand2square integer paste offsets.
        ox = float((int(side) - int(width)) // 2)
        oy = float((int(side) - int(height)) // 2)
        wp, hp = side, side
    else:
        ox = oy = 0.0
        wp, hp = width, height

    if do_center_crop and "shortest_edge" in size:
        shortest = float(size["shortest_edge"])
        scale = shortest / min(wp, hp)
        wr, hr = wp * scale, hp * scale
        cx = (wr - canvas_w) / 2.0
        cy = (hr - canvas_h) / 2.0
        return {
            "mode": "center_crop",
            "canvas_h": float(canvas_h),
            "canvas_w": float(canvas_w),
            "ox": ox,
            "oy": oy,
            "sx": scale,
            "sy": scale,
            "cx": cx,
            "cy": cy,
            "wp": wp,
            "hp": hp,
            "aspect_ratio": image_aspect_ratio,
        }

    # Direct resize (e.g. the offline dummy processor or a processor without a
    # centre crop).  Target dimensions come from ``size`` height/width when
    # available, otherwise from the crop/canvas size.
    if isinstance(size, dict) and "height" in size and "width" in size:
        rh, rw = float(size["height"]), float(size["width"])
    elif isinstance(crop, dict) and "height" in crop and "width" in crop:
        rh, rw = float(crop["height"]), float(crop["width"])
    else:
        rh, rw = float(canvas_h), float(canvas_w)
    return {
        "mode": "resize",
        "canvas_h": rh,
        "canvas_w": rw,
        "ox": ox,
        "oy": oy,
        "sx": rw / wp,
        "sy": rh / hp,
        "cx": 0.0,
        "cy": 0.0,
        "wp": wp,
        "hp": hp,
        "aspect_ratio": image_aspect_ratio,
    }


def boxes_to_canvas(
    boxes_px: torch.Tensor,
    orig_size: Sequence[int],
    processor,
    image_aspect_ratio: str = "square",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Transform pixel ``xyxy`` boxes into normalized CLIP-canvas coordinates.

    Returns ``(boxes_norm [M,4], valid [M] bool)``.  Boxes completely outside
    the visible crop (or degenerate after clipping) get ``valid=False`` and are
    still returned (zero-area boxes are clipped); callers use the mask to drop
    them from attention and losses.
    """
    geom = image_geometry(orig_size, processor, image_aspect_ratio)
    boxes = torch.as_tensor(boxes_px, dtype=torch.float32).reshape(-1, 4).clone()
    if boxes.shape[0] == 0:
        return boxes, torch.zeros((0,), dtype=torch.bool)
    orig_valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    x1 = (boxes[:, 0] + geom["ox"]) * geom["sx"] - geom["cx"]
    x2 = (boxes[:, 2] + geom["ox"]) * geom["sx"] - geom["cx"]
    y1 = (boxes[:, 1] + geom["oy"]) * geom["sy"] - geom["cy"]
    y2 = (boxes[:, 3] + geom["oy"]) * geom["sy"] - geom["cy"]
    norm = torch.stack([x1, y1, x2, y2], dim=-1)
    norm[:, [0, 2]] = norm[:, [0, 2]] / geom["canvas_w"]
    norm[:, [1, 3]] = norm[:, [1, 3]] / geom["canvas_h"]
    norm = torch.clamp(norm, 0.0, 1.0)
    valid = (
        orig_valid
        & (norm[:, 2] > norm[:, 0] + 1e-6)
        & (norm[:, 3] > norm[:, 1] + 1e-6)
    )
    return norm, valid


def _expand2square(pil_img: Image.Image, background_color) -> Image.Image:
    width, height = pil_img.size
    if width == height:
        return pil_img
    side = max(width, height)
    canvas = Image.new(pil_img.mode, (side, side), background_color)
    if width > height:
        canvas.paste(pil_img, (0, (width - height) // 2))
    else:
        canvas.paste(pil_img, ((height - width) // 2, 0))
    return canvas


def build_canvas_image(
    image: Image.Image,
    processor,
    image_aspect_ratio: str = "square",
) -> Tuple[Image.Image, Dict[str, float]]:
    """Reconstruct the RGB image fed to CLIP (before normalization).

    Used by the offline preparation script to compute local Laplacian clarity
    on the same resized/padded canvas that the frozen vision tower sees.
    """
    geom = image_geometry(image.size, processor, image_aspect_ratio)
    mean = getattr(processor, "image_mean", None)
    if mean is not None:
        bg = tuple(int(max(0, min(255, round(float(c) * 255)))) for c in mean[:3])
    else:
        bg = (128, 128, 128)
    img = image.convert("RGB")
    if image_aspect_ratio == "pad":
        img = _expand2square(img, bg)

    if geom["mode"] == "center_crop":
        rw = max(1, int(round(geom["wp"] * geom["sx"])))
        rh = max(1, int(round(geom["hp"] * geom["sy"])))
        if img.size != (rw, rh):
            img = img.resize((rw, rh), Image.BILINEAR)
        canvas_w, canvas_h = int(geom["canvas_w"]), int(geom["canvas_h"])
        if img.size[0] < canvas_w or img.size[1] < canvas_h:
            padded = Image.new(
                "RGB", (max(canvas_w, img.size[0]), max(canvas_h, img.size[1])), bg
            )
            padded.paste(
                img,
                (
                    (padded.size[0] - img.size[0]) // 2,
                    (padded.size[1] - img.size[1]) // 2,
                ),
            )
            img = padded
        x0 = (img.size[0] - canvas_w) // 2
        y0 = (img.size[1] - canvas_h) // 2
        img = img.crop((x0, y0, x0 + canvas_w, y0 + canvas_h))
    else:
        img = img.resize((int(geom["canvas_w"]), int(geom["canvas_h"])), Image.BILINEAR)
    return img, geom


def local_visual_stats(
    canvas_image: Image.Image,
    boxes_norm: torch.Tensor,
    valid_mask: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Compute per-box ``v_j^stat`` and self-supervised ``s_vis``.

    For every valid box the two stat channels are

    * channel 0: ``log1p(h_eff) / log1p(canvas_h)`` where ``h_eff`` is the box
      height in pixels on the CLIP canvas (effective pixel height);
    * channel 1: ``log1p(laplacian_variance) / log1p(VIS_LAPLACIAN_REF)`` on
      the grayscale crop in the same canvas.

    The self-supervised visual quality target is the mean of both normalized
    channels, in ``[0, 1]``.  Invalid boxes receive zero stats/targets.
    """
    gray = torch.from_numpy(
        np.asarray(canvas_image.convert("L"), dtype=np.float32)
    )  # [H, W], 0..255
    height, width = int(gray.shape[0]), int(gray.shape[1])
    boxes = torch.as_tensor(boxes_norm, dtype=torch.float32).reshape(-1, 4)
    m = boxes.shape[0]
    stats = torch.zeros((m, 2), dtype=torch.float32)
    target = torch.zeros((m, 1), dtype=torch.float32)
    if m == 0:
        return stats, target
    if valid_mask is None:
        valid_mask = torch.ones((m,), dtype=torch.bool)
    valid_mask = valid_mask.to(torch.bool)

    kernel = torch.tensor(
        [[0.0, 1.0, 0.0], [1.0, -4.0, 1.0], [0.0, 1.0, 0.0]], dtype=torch.float32
    ).view(1, 1, 3, 3)

    for j in range(m):
        if not bool(valid_mask[j]):
            continue
        x1, y1, x2, y2 = [float(v) for v in boxes[j].tolist()]
        x1 = max(0.0, min(1.0, x1))
        y1 = max(0.0, min(1.0, y1))
        x2 = max(0.0, min(1.0, x2))
        y2 = max(0.0, min(1.0, y2))
        if x2 <= x1 or y2 <= y1:
            continue
        h_eff = (y2 - y1) * float(height)
        px1 = max(0, min(width - 1, int(math.floor(x1 * width))))
        px2 = max(px1 + 1, min(width, int(math.ceil(x2 * width))))
        py1 = max(0, min(height - 1, int(math.floor(y1 * height))))
        py2 = max(py1 + 1, min(height, int(math.ceil(y2 * height))))
        crop = gray[py1:py2, px1:px2].unsqueeze(0).unsqueeze(0)
        crop = F.pad(crop, (1, 1, 1, 1), mode="replicate")
        lap = F.conv2d(crop, kernel, padding=0)
        lap_var = float(lap.var(unbiased=False)) if lap.numel() > 1 else 0.0
        lap_var = max(lap_var, 0.0)
        h_norm = math.log1p(h_eff) / math.log1p(max(float(height), 2.0))
        lap_norm = math.log1p(lap_var) / math.log1p(VIS_LAPLACIAN_REF)
        h_norm = float(min(1.0, max(0.0, h_norm)))
        lap_norm = float(min(1.0, max(0.0, lap_norm)))
        stats[j, 0] = h_norm
        stats[j, 1] = lap_norm
        target[j, 0] = 0.5 * (h_norm + lap_norm)
    return stats, target


def patch_centers(
    grid_h: int, grid_w: int, device=None, dtype=torch.float32
) -> torch.Tensor:
    """Normalized ``(x, y)`` centres of the CLIP patch grid, shape ``[N, 2]``."""
    rows = torch.arange(grid_h, device=device, dtype=dtype)
    cols = torch.arange(grid_w, device=device, dtype=dtype)
    py = (rows + 0.5) / float(grid_h)
    px = (cols + 0.5) / float(grid_w)
    yy, xx = torch.meshgrid(py, px, indexing="ij")
    return torch.stack([xx.reshape(-1), yy.reshape(-1)], dim=-1)
