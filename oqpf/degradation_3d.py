"""Point-cloud degradation simulators and 2D-grid feature alignment for OQPF.

Two kinds of objects flow through this module:

* raw point clouds, ``points`` of shape ``[M, 3]`` (camera or world frame), and
* grid-level token bundles, ``pt_tokens [N, C]`` + ``token_has_point [N]``
  produced by :func:`project_points_to_grid`.

Each degradation operator accepts either representation:

    >>> pts = apply_random_dropout(points, 0.5)              # raw cloud
    >>> tok, has = apply_random_dropout(                     # precomputed grid
    ...     pt_tokens=tok, token_has_point=has, drop_ratio=0.5)

The mapping from points to the visual token grid mirrors ``oqpf.quality`` so
that the geometric badness ``s_P`` used as an auxiliary target is computed on
exactly the same partition that the connector consumes.
"""

from __future__ import annotations

import math
from typing import Iterable, Optional

import torch
import torch.nn as nn

from .quality import observation_quality_from_points


# ---------------------------------------------------------------------------
# Intrinsics / extrinsics helpers
# ---------------------------------------------------------------------------

def _as_intrinsics(intrinsics, img_size):
    """Return ``(fx, fy, cx, cy)`` from a 3x3 matrix, dict or 4-tuple."""
    if intrinsics is None:
        w, h = float(img_size[0]), float(img_size[1])
        # 60 degree horizontal FOV pinhole camera.
        fx = fy = (w / 2.0) / math.tan(0.5235987756)
        return float(fx), float(fy), w / 2.0, h / 2.0
    if isinstance(intrinsics, dict):
        return (
            float(intrinsics["fx"]),
            float(intrinsics["fy"]),
            float(intrinsics["cx"]),
            float(intrinsics["cy"]),
        )
    t = torch.as_tensor(intrinsics, dtype=torch.float64)
    if t.shape == (3, 3):
        return float(t[0, 0]), float(t[1, 1]), float(t[0, 2]), float(t[1, 2])
    if t.numel() == 4:
        t = t.reshape(4)
        return float(t[0]), float(t[1]), float(t[2]), float(t[3])
    raise ValueError(f"cannot parse intrinsics with shape {tuple(t.shape)}")


def _to_camera(points, extrinsics):
    """Apply a world->camera transform ``[R|t]`` (4x4 or 3x4). ``None`` is identity."""
    if extrinsics is None:
        return points
    if isinstance(extrinsics, dict):
        rot = torch.as_tensor(extrinsics["R"], dtype=points.dtype, device=points.device)
        trans = torch.as_tensor(extrinsics["t"], dtype=points.dtype, device=points.device)
        return points @ rot.t() + trans
    x = torch.as_tensor(extrinsics, dtype=points.dtype, device=points.device)
    if x.shape == (4, 4):
        rot, trans = x[:3, :3], x[:3, 3]
    elif x.shape == (3, 4):
        rot, trans = x[:3, :3], x[:, 3]
    else:
        raise ValueError(f"cannot parse extrinsics with shape {tuple(x.shape)}")
    return points @ rot.t() + trans


def _project(points, intrinsics, img_size):
    """Project camera-space points. Returns ``(u, v, z, in_front)``."""
    fx, fy, cx, cy = _as_intrinsics(intrinsics, img_size)
    z = points[:, 2]
    in_front = z > 1e-6
    z_safe = z.clamp_min(1e-6)
    u = fx * points[:, 0] / z_safe + cx
    v = fy * points[:, 1] / z_safe + cy
    return u, v, z, in_front


# ---------------------------------------------------------------------------
# Degradation operators
# ---------------------------------------------------------------------------

def _grid_random_dropout(pt_tokens, token_has_point, drop_ratio, generator=None):
    has = token_has_point.clone()
    valid_idx = has.nonzero(as_tuple=False).squeeze(1)
    n_drop = int(round(valid_idx.numel() * float(drop_ratio)))
    if n_drop > 0:
        perm = torch.randperm(valid_idx.numel(), generator=generator).to(valid_idx.device)
        drop_idx = valid_idx[perm[:n_drop]]
        has[drop_idx] = False
        pt_tokens = pt_tokens.clone()
        pt_tokens[drop_idx] = 0.0
    return pt_tokens, has


def apply_random_dropout(
    points: Optional[torch.Tensor] = None,
    drop_ratio: float = 0.5,
    generator: Optional[torch.Generator] = None,
    *,
    pt_tokens: Optional[torch.Tensor] = None,
    token_has_point: Optional[torch.Tensor] = None,
):
    """Simulate LiDAR sparsity (long range, rain, fog) by dropping points.

    * raw cloud mode (``points``): returns ``[K, 3]`` with ``K = M*(1-ratio)``;
    * grid mode (``pt_tokens`` + ``token_has_point``): zeroes the dropped
      tokens and clears their ``token_has_point`` flag.
    """
    if drop_ratio <= 0:
        return points if points is not None else (pt_tokens, token_has_point)
    if pt_tokens is not None:
        if token_has_point is None:
            raise ValueError("token_has_point is required in grid mode")
        return _grid_random_dropout(pt_tokens, token_has_point, drop_ratio, generator)
    if points is None:
        raise ValueError("pass either `points` or `pt_tokens`/`token_has_point`")
    n = points.shape[0]
    n_keep = int(round(n * (1.0 - float(drop_ratio))))
    if n_keep >= n:
        return points
    perm = torch.randperm(n, generator=generator, device=points.device)
    return points[perm[:n_keep]]


def _grid_spatial_hole(pt_tokens, token_has_point, hole_ratio, grid_size, generator=None):
    gh, gw = int(grid_size[0]), int(grid_size[1])
    area = max(1, int(round(hole_ratio * gh * gw)))
    side = max(1, int(round(area ** 0.5)))
    side_h = min(gh, side)
    side_w = min(gw, max(1, area // side_h))
    top = int(torch.randint(0, max(1, gh - side_h + 1), (1,), generator=generator))
    left = int(torch.randint(0, max(1, gw - side_w + 1), (1,), generator=generator))
    hole = torch.zeros(gh, gw, dtype=torch.bool, device=token_has_point.device)
    hole[top : top + side_h, left : left + side_w] = True
    hole = hole.reshape(-1)
    has = token_has_point.clone() & ~hole
    pt_tokens = pt_tokens.clone()
    pt_tokens[hole] = 0.0
    return pt_tokens, has


def apply_spatial_hole(
    points: Optional[torch.Tensor] = None,
    hole_ratio: float = 0.25,
    intrinsics=None,
    extrinsics=None,
    img_size: Iterable[int] = (336, 336),
    grid_size: Iterable[int] = (24, 24),
    generator: Optional[torch.Generator] = None,
    *,
    pt_tokens: Optional[torch.Tensor] = None,
    token_has_point: Optional[torch.Tensor] = None,
):
    """Simulate mirror / sunlight sensor blind spots with a local hole.

    * raw cloud mode: if ``intrinsics`` is given the hole is a rectangle in
      image space (exactly what the visual grid would see); otherwise a
      random axis-aligned box in the camera x-y plane is removed.
    * grid mode: a rectangular block of cells (about ``hole_ratio`` of the
      grid) is zeroed and untagged.
    """
    if hole_ratio <= 0:
        return points if points is not None else (pt_tokens, token_has_point)
    if pt_tokens is not None:
        if token_has_point is None:
            raise ValueError("token_has_point is required in grid mode")
        return _grid_spatial_hole(
            pt_tokens, token_has_point, hole_ratio, grid_size, generator
        )
    if points is None:
        raise ValueError("pass either `points` or `pt_tokens`/`token_has_point`")

    if intrinsics is not None or extrinsics is not None:
        cam = _to_camera(points, extrinsics)
        u, v, _, in_front = _project(cam, intrinsics, img_size)
        w, h = float(img_size[0]), float(img_size[1])
        side = float(hole_ratio) ** 0.5
        side_w, side_h = w * side, h * side
        u0 = float(torch.rand(1, generator=generator)) * max(1e-6, w - side_w)
        v0 = float(torch.rand(1, generator=generator)) * max(1e-6, h - side_h)
        inside = (
            in_front
            & (u >= u0)
            & (u <= u0 + side_w)
            & (v >= v0)
            & (v <= v0 + side_h)
        )
        return points[~inside]

    # No camera model: remove a spatial box in the x-y plane.
    xy = points[:, :2]
    lo = xy.min(dim=0).values
    hi = xy.max(dim=0).values
    extent = (hi - lo).clamp_min(1e-6)
    side = float(hole_ratio) ** 0.5
    side_len = extent * side
    centre = lo + torch.rand(2, generator=generator, device=points.device) * (
        extent - side_len
    ).clamp_min(0.0)
    inside = ((xy >= centre) & (xy <= centre + side_len)).all(dim=-1)
    return points[~inside]


def apply_gaussian_noise(
    points: Optional[torch.Tensor] = None,
    std: float = 0.03,
    generator: Optional[torch.Generator] = None,
    *,
    pt_tokens: Optional[torch.Tensor] = None,
    token_has_point: Optional[torch.Tensor] = None,
):
    """Simulate range jitter.

    * raw cloud mode: ``points + N(0, std)`` in metric units.
    * grid mode: features of valid tokens are perturbed by ``N(0, std)`` in
      feature space (useful to stress-test the connector without a cloud).
    """
    if std <= 0:
        return points if points is not None else (pt_tokens, token_has_point)
    if pt_tokens is not None:
        noise = torch.randn(
            pt_tokens.shape,
            generator=generator,
            device=pt_tokens.device,
            dtype=pt_tokens.dtype,
        ) * float(std)
        has = token_has_point
        if has is None:
            has = torch.ones(pt_tokens.shape[:-1], dtype=torch.bool)
        return (
            pt_tokens + noise.to(pt_tokens.dtype) * has.unsqueeze(-1).to(pt_tokens.dtype),
            has,
        )
    if points is None:
        raise ValueError("pass either `points` or `pt_tokens`/`token_has_point`")
    return points + torch.randn(points.shape, generator=generator) * float(std)


# ---------------------------------------------------------------------------
# Grid alignment: points -> per-patch features, quality targets, masks
# ---------------------------------------------------------------------------

def _padded_patch_points(points, patch_idx, num_patches, max_points):
    """Gather points into ``[num_patches, max_points, 3]`` plus a validity mask."""
    device = points.device
    padded = torch.zeros(num_patches, max_points, 3, dtype=points.dtype, device=device)
    mask = torch.zeros(num_patches, max_points, dtype=torch.bool, device=device)
    if points.numel() == 0:
        return padded, mask

    order = torch.argsort(patch_idx, stable=True)
    sorted_idx = patch_idx[order]
    sorted_pts = points[order]
    counts = torch.bincount(patch_idx, minlength=num_patches)
    starts = torch.cat(
        [torch.zeros(1, dtype=torch.long, device=device), counts.cumsum(0)[:-1]]
    )
    rank = torch.arange(sorted_pts.shape[0], device=device) - starts[sorted_idx]
    keep = rank < max_points
    target = sorted_idx[keep] * max_points + rank[keep]
    flat_pts = padded.view(num_patches * max_points, 3)
    flat_pts.index_copy_(0, target, sorted_pts[keep])
    padded = flat_pts.view(num_patches, max_points, 3)
    flat_mask = mask.view(-1)
    flat_mask.index_fill_(0, target, True)
    mask = flat_mask.view(num_patches, max_points)
    return padded, mask


def project_points_to_grid(
    points: torch.Tensor,
    intrinsics=None,
    extrinsics=None,
    img_size: Iterable[int] = (336, 336),
    grid_size: Iterable[int] = (24, 24),
    encoder: Optional[nn.Module] = None,
    max_points_per_patch: int = 64,
    nominal_per_patch: Optional[float] = None,
    freeze_encoder: bool = True,
) -> dict:
    """Project a 3D cloud onto the visual token grid and build OQPF targets.

    Parameters
    ----------
    points : [M, 3]
        Cloud in world (if ``extrinsics`` is given) or camera frame.
    intrinsics : 3x3 matrix, dict ``{fx,fy,cx,cy}`` or 4-tuple. Defaults to a
        60-degree pinhole camera for ``img_size``.
    extrinsics : world->camera ``[4,4]`` / ``[3,4]`` (or ``{"R","t"}``).
    encoder : optional callable ``(points[N, P, 3], mask[N, P]) -> [N, C]``
        producing ``pt_tokens`` (frozen Point-MAE or ``LightweightPointNet``).
    nominal_per_patch : expected point count of a fully occupied patch. Pass
        the clean-cloud value to keep ``density`` comparable across degraded
        conditions; ``None`` derives it from this cloud.
    freeze_encoder : run the encoder under ``torch.no_grad()``.

    Returns
    -------
    dict with
        ``pt_tokens`` [N, C] or None, ``patch_coords`` [N, 2] long,
        ``token_mask`` [N] bool, ``token_has_point`` [N] bool,
        ``s_P`` [N, 1] float, ``r_P`` [N, 3] float,
        ``patch_counts`` [N] long, ``patch_feature_stats`` [N, 8] float.
    """
    points = torch.as_tensor(points, dtype=torch.float32).reshape(-1, 3)
    gh, gw = int(grid_size[0]), int(grid_size[1])
    num_patches = gh * gw
    h, w = int(img_size[0]), int(img_size[1])
    sx, sy = max(1, w // gw), max(1, h // gh)
    patch_area = sx * sy

    cam = _to_camera(points, extrinsics)
    u, v, _, in_front = _project(cam, intrinsics, img_size)
    inside = (
        in_front
        & (u >= 0)
        & (u < w)
        & (v >= 0)
        & (v < h)
    )
    pts = points[inside]
    uu = u[inside].floor().long().clamp(0, w - 1)
    vv = v[inside].floor().long().clamp(0, h - 1)
    gx = (uu // sx).clamp(0, gw - 1)
    gy = (vv // sy).clamp(0, gh - 1)
    patch_idx = (gy * gw + gx).long()
    local_idx = ((vv % sy) * sx + (uu % sx)).long()

    counts = torch.bincount(patch_idx, minlength=num_patches).long()
    token_has_point = counts > 0

    if nominal_per_patch is None:
        nominal_per_patch = max(1.0, float(pts.shape[0]) / float(num_patches))

    quality = observation_quality_from_points(
        pts,
        patch_idx,
        local_idx,
        num_patches=num_patches,
        patch_area=patch_area,
        nominal_per_patch=float(nominal_per_patch),
        min_points=3,
    )
    r_P = quality["r_P"][0]  # [N, 3]
    s_P = quality["s_P"][0]  # [N, 1]

    ys, xs = torch.meshgrid(
        torch.arange(gh), torch.arange(gw), indexing="ij"
    )
    patch_coords = torch.stack([ys.flatten(), xs.flatten()], dim=-1).long()
    token_mask = torch.ones(num_patches, dtype=torch.bool)

    padded, pad_mask = _padded_patch_points(
        pts, patch_idx, num_patches, max_points_per_patch
    )
    # Lightweight per-patch geometric statistics (always returned).
    cnt = counts.clamp_min(1).to(pts.dtype).unsqueeze(-1)
    centroid = padded.sum(1) / cnt
    sq_mean = (padded**2).sum(1) / cnt
    std = (sq_mean - centroid**2).clamp_min(0).sqrt()
    z_span = (
        padded[:, :, 2].masked_fill(~pad_mask, float("-inf")).max(1).values
        - padded[:, :, 2].masked_fill(~pad_mask, float("inf")).min(1).values
    )
    z_span = torch.where(counts > 0, z_span, torch.zeros_like(z_span))
    patch_feature_stats = torch.cat(
        [centroid, std, counts.to(pts.dtype).unsqueeze(-1), z_span.unsqueeze(-1)],
        dim=-1,
    )

    pt_tokens = None
    if encoder is not None:
        with torch.set_grad_enabled(not freeze_encoder):
            pt_tokens = encoder(padded, pad_mask)
        pt_tokens = torch.as_tensor(pt_tokens).reshape(num_patches, -1)

    return {
        "pt_tokens": pt_tokens,
        "patch_coords": patch_coords,
        "token_mask": token_mask,
        "token_has_point": token_has_point,
        "s_P": s_P,
        "r_P": r_P,
        "patch_counts": counts,
        "patch_feature_stats": patch_feature_stats,
    }


# ---------------------------------------------------------------------------
# Feature encoders
# ---------------------------------------------------------------------------

class LightweightPointNet(nn.Module):
    """Small PointNet-style encoder usable as the frozen ``pt_tokens`` source.

    Input: ``points [N, P, 3]`` and boolean ``mask [N, P]``. Output: ``[N, out_dim]``
    (``1152`` by default, matching Point-MAE features).
    """

    def __init__(self, out_dim: int = 1152, hidden: int = 128):
        super().__init__()
        self.out_dim = out_dim
        self.encoder = nn.Sequential(
            nn.Conv1d(3, 64, 1),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.Conv1d(64, hidden, 1),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
            nn.Conv1d(hidden, out_dim, 1),
        )

    def forward(self, points: torch.Tensor, mask: Optional[torch.Tensor] = None):
        x = points.transpose(1, 2)  # [N, 3, P]
        feats = self.encoder(x)  # [N, C, P]
        if mask is not None:
            feats = feats.masked_fill(~mask.unsqueeze(1), -1e9)
        pooled = feats.max(dim=-1).values  # [N, C]
        if mask is not None:
            empty = ~mask.any(dim=1)
            pooled = torch.where(empty.unsqueeze(-1), torch.zeros_like(pooled), pooled)
        return pooled


def load_point_encoder(spec: str = "pointnet", out_dim: int = 1152):
    """Build a frozen feature encoder.

    ``spec`` is either ``"pointnet"`` or ``"module:factory"`` where
    ``factory(out_dim=...)`` returns a module/callable with the
    ``(points, mask) -> [N, C]`` contract. This is the hook for plugging in a
    frozen Point-MAE checkpoint without vendoring it here.
    """
    if spec == "pointnet":
        net = LightweightPointNet(out_dim=out_dim)
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
        return net
    if ":" not in spec:
        raise ValueError(
            f"unknown encoder spec {spec!r}; use 'pointnet' or 'module:factory'"
        )
    module_name, factory_name = spec.split(":", 1)
    import importlib

    module = importlib.import_module(module_name)
    factory = getattr(module, factory_name)
    net = factory(out_dim=out_dim)
    if isinstance(net, nn.Module):
        net.eval()
        for p in net.parameters():
            p.requires_grad_(False)
    return net