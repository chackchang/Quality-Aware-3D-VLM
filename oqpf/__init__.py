"""OQPF (Observation-Quality-aware Point Fusion) core operators.

Only the self-contained math modules are vendored into Quality-Aware-3D-VLM:
``local_mix`` (sparse neighbourhood mixing), ``vae`` (shared/private VAE) and
``quality`` (label-free local observation quality). The dataset, segmentation
head, pretrained weights and the training-time fusion/loss blocks of the
original research repository are intentionally not included.
"""

from .local_mix import SparseLocalMix
from .quality import (
    DEFAULT_QUALITY_WEIGHTS,
    observation_quality_from_points,
    organized_pc_patch_points,
)
from .vae import SharedPrivateVAE, SharedVAE

__all__ = [
    "SparseLocalMix",
    "SharedVAE",
    "SharedPrivateVAE",
    "DEFAULT_QUALITY_WEIGHTS",
    "organized_pc_patch_points",
    "observation_quality_from_points",
]
