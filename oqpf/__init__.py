"""OQPF core operators for the OCR region-level context adapter.

Exports the OCR context gating module and geometric/visual-quality helpers.
The legacy 3D point-cloud / 24x24 grid gPoE operators were removed in the
OCR refactor.
"""

from .ocr_context import OCRContextGatedModule
from .ocr_features import (
    OCR_CONDITIONS,
    SUPPORTED_ASPECT_RATIOS,
    VIS_LAPLACIAN_REF,
    boxes_to_canvas,
    build_canvas_image,
    image_geometry,
    local_visual_stats,
    patch_centers,
)

__all__ = [
    "OCRContextGatedModule",
    "OCR_CONDITIONS",
    "SUPPORTED_ASPECT_RATIOS",
    "VIS_LAPLACIAN_REF",
    "boxes_to_canvas",
    "build_canvas_image",
    "image_geometry",
    "local_visual_stats",
    "patch_centers",
]
