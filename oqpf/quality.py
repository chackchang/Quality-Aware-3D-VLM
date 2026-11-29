"""Local observation quality computed on the 3D points of each patch.

For every patch ``k`` we take the points whose projection falls inside that
patch and compute the label-free vector

    r_P^k = [density, hole fraction, plane-fit residual]

then reduce it to a scalar badness score

    s_P^k = w^T r_P^k

with fixed weights ``w`` (default ``(-1, 1, 1)``).

Definitions
-----------
* ``density`` : number of points assigned to the patch divided by the expected
  number of points for a fully occupied patch. The expectation is
  ``patch_area * (H * W) / (image_size^2)`` for a native organized cloud of
  shape ``[H, W, 3]``; this normalisation keeps density comparable across
  sensor resolutions and in ``[0, 1]`` for a complete patch.
* ``hole`` : ``1 - (occupied local pixels) / patch_area``. A local pixel is a
  ``(pixel, patch)`` position in the ``stride x stride`` image block; it is
  occupied when at least one 3D point projects there.
* ``residual`` : ``sqrt(lambda_min) / rms_radius`` of the PCA fit on the patch
  points. It is scale-free and in ``[0, 1]``; patches with fewer than
  ``min_points`` points get 1.0.

Note that density and hole are not complements when the native cloud has more
pixels than the model grid: density sees sub-pixel sparsity, hole only sees
fully missing local pixels.
"""

from __future__ import annotations

from typing import Iterable

import torch

DEFAULT_QUALITY_WEIGHTS = (-1.0, 1.0, 1.0)


def organized_pc_patch_points(
    organized_pc: torch.Tensor,
    image_size: int,
    grid: int,
    stride: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project native organized-cloud points onto the model patch grid.

    Parameters
    ----------
    organized_pc : [1,3,H,W] or [3,H,W]
        Native organized point cloud (all-zero pixels are missing).
    image_size, grid, stride : int
        Model input size, patch grid and pixel stride (``image_size = grid*stride``).

    Returns
    -------
    points : [N,3] float
    patch_idx : [N] long in ``[0, grid*grid)``
    local_idx : [N] long in ``[0, stride*stride)``
        Position of the projected pixel inside its patch block.
    """
    if organized_pc.dim() == 4:
        if organized_pc.shape[0] != 1:
            raise ValueError(f"expected batch size 1, got {organized_pc.shape[0]}")
        pc = organized_pc[0]
    elif organized_pc.dim() == 3:
        pc = organized_pc
    else:
        raise ValueError(f"organized_pc must be [1,3,H,W] or [3,H,W], got {tuple(organized_pc.shape)}")
    if pc.shape[0] != 3:
        raise ValueError(f"organized_pc must have 3 channels, got {pc.shape[0]}")

    _, h, w = pc.shape
    pc = pc.permute(1, 2, 0).contiguous()          # [H, W, 3]
    # Same missing-point convention as M3DM: a point is valid only when all
    # three coordinates are non-zero.
    valid = (pc != 0).all(-1)                       # [H, W]
    y, x = valid.nonzero(as_tuple=True)             # native pixel coords
    points = pc[y, x]                               # [N, 3]

    # Map native pixels onto the model grid (nearest/floor).
    ym = (y * image_size) // h
    xm = (x * image_size) // w
    patch_idx = (ym // stride) * grid + (xm // stride)
    local_idx = (ym % stride) * stride + (xm % stride)
    return points, patch_idx.long(), local_idx.long()


def observation_quality_from_points(
    points: torch.Tensor,
    patch_idx: torch.Tensor,
    local_idx: torch.Tensor,
    num_patches: int,
    patch_area: int,
    nominal_per_patch: float = 1.0,
    weights: Iterable[float] = DEFAULT_QUALITY_WEIGHTS,
    min_points: int = 3,
    eps: float = 1e-6,
    chunk_size: int = 1 << 20,
) -> dict[str, torch.Tensor]:
    """Compute ``r_P`` and ``s_P`` from the points assigned to each patch.

    Parameters
    ----------
    points : [N,3]
    patch_idx : [N] long, patch assignment of each point in ``[0, num_patches)``.
    local_idx : [N] long, local pixel position in ``[0, patch_area)``.
    num_patches : int, ``grid * grid``.
    patch_area : int, ``stride * stride``.
    nominal_per_patch : float
        Expected point count of a fully occupied patch, used to normalise
        density (see the module docstring).
    weights : sequence of 3 floats
    min_points : int
        Patches with fewer points get the maximum residual.

    Returns
    -------
    dict with ``r_P`` : [1, num_patches, 3] and ``s_P`` : [1, num_patches, 1].
    """
    if points.dim() != 2 or points.shape[1] != 3:
        raise ValueError(f"points must be [N,3], got {tuple(points.shape)}")
    device = points.device
    dtype = points.dtype

    patch_idx = patch_idx.to(device=device, dtype=torch.long)
    local_idx = local_idx.to(device=device, dtype=torch.long)
    weight = torch.tensor(tuple(weights), dtype=dtype, device=device).view(1, 3)

    counts = torch.bincount(patch_idx, minlength=num_patches).to(dtype)  # [K]
    density = counts / float(patch_area * nominal_per_patch)

    # Occupied local pixels per patch: a local pixel counts once even if several
    # native points project onto it.
    key = patch_idx * patch_area + local_idx
    occupancy = torch.bincount(key, minlength=num_patches * patch_area)
    occupancy = occupancy.reshape(num_patches, patch_area)
    occupied = (occupancy > 0).sum(-1).to(dtype)                       # [K]
    hole = 1.0 - occupied / float(patch_area)

    # Per-patch first and second moments for the plane fit. Chunked so a dense
    # native cloud does not materialise an [N,3,3] tensor at once.
    sums = torch.zeros(num_patches, 3, dtype=dtype, device=device)
    second = torch.zeros(num_patches, 3, 3, dtype=dtype, device=device)
    for start in range(0, points.shape[0], chunk_size):
        stop = start + chunk_size
        pts = points[start:stop]
        idx = patch_idx[start:stop]
        sums.index_add_(0, idx, pts)
        second.index_add_(0, idx, pts.unsqueeze(2) * pts.unsqueeze(1))

    denom = counts.clamp_min(1.0)
    mean = sums / denom.view(-1, 1)
    cov = second / denom.view(-1, 1, 1) - mean.unsqueeze(2) * mean.unsqueeze(1)
    cov = 0.5 * (cov + cov.transpose(1, 2))
    eigvals = torch.linalg.eigvalsh(cov)                  # ascending, [K,3]
    residual = eigvals[..., 0].clamp_min(0.0).sqrt()
    radius = eigvals.sum(-1).clamp_min(0.0).sqrt()        # RMS distance to mean
    residual = (residual / (radius + eps)).clamp(0.0, 1.0)

    enough = counts >= min_points
    residual = torch.where(enough, residual, torch.ones_like(residual))

    r_P = torch.stack([density, hole, residual], dim=-1)  # [K,3]
    s_P = (r_P * weight).sum(-1, keepdim=True)            # [K,1]
    return {"r_P": r_P.unsqueeze(0), "s_P": s_P.unsqueeze(0)}
