"""Sparse local neighbourhood mixing on the native 8x8 token grid.

DINO already performs global self-attention inside the RoI and Point-MAE
aggregates 3D neighbours.  This module adds a cheap image-grid neighbourhood
(1 or 2 rings) *after* the modality projections and *before* the
shared/private decomposition.  It is residual and initialized as identity, so
the model can learn to ignore it.

The token grid is sparse: only ``N`` RoI cells exist, with global coordinates
``(gy, gx)``.  We build a per-sample ``Gy*Gx`` lookup table and gather the
neighbours of every token; padding tokens never participate.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class SparseLocalMix(nn.Module):
    def __init__(
        self,
        dim: int,
        radius: int = 1,
        mode: str = "conv",
        init_scale: float = 0.1,
    ):
        super().__init__()
        if mode not in ("conv", "mean"):
            raise ValueError(f"local_mix mode must be 'conv' or 'mean', got {mode}")
        self.dim = dim
        self.radius = int(radius)
        self.mode = mode
        self.offsets = [
            (dy, dx)
            for dy in range(-self.radius, self.radius + 1)
            for dx in range(-self.radius, self.radius + 1)
            if dy or dx
        ]
        if self.radius > 0 and self.mode == "conv":
            self.weight = nn.Parameter(
                torch.zeros(len(self.offsets), dim)
            )
        else:
            self.register_parameter("weight", None)
        self.gamma = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(
        self,
        x: torch.Tensor,                 # [B,N,D]
        coords: torch.Tensor,            # [B,N,2] global (gy,gx)
        token_mask: torch.Tensor,        # [B,N] bool
        grid_size: tuple[int, int],      # (Gy,Gx)
        own_valid: torch.Tensor | None = None,  # [B,N] bool, point modality
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(mixed, ctx_valid)``.

        ``ctx_valid`` is ``token_mask`` for RGB and, for points, tokens that
        have an own point or a neighbouring token with an own point.
        """
        b, n, _ = x.shape
        if self.radius <= 0:
            ctx = token_mask if own_valid is None else own_valid
            return x, ctx

        gy, gx = int(grid_size[0]), int(grid_size[1])
        out = x.clone()
        ctx = token_mask.clone() if own_valid is None else own_valid.clone()
        coords = coords.to(torch.long)

        for bi in range(b):
            valid = token_mask[bi].bool()
            valid = valid & (coords[bi, :, 0] >= 0) & (
                coords[bi, :, 0] < gy
            ) & (coords[bi, :, 1] >= 0) & (coords[bi, :, 1] < gx)
            own = own_valid[bi].bool() if own_valid is not None else valid
            lookup = torch.full(
                (gy * gx,), -1, dtype=torch.long, device=x.device
            )
            idx = valid.nonzero(as_tuple=False).squeeze(1)
            if idx.numel():
                key = (
                    coords[bi, idx, 0] * gx + coords[bi, idx, 1]
                )
                lookup[key] = idx

            cy = coords[bi, :, 0]
            cx = coords[bi, :, 1]
            delta = torch.zeros_like(out[bi])
            norm = torch.zeros(
                (n, 1), dtype=out.dtype, device=out.device
            )
            weight_idx = 0
            for dy, dx in self.offsets:
                ny = cy + dy
                nx = cx + dx
                inb = (ny >= 0) & (ny < gy) & (nx >= 0) & (nx < gx)
                key = (ny.clamp(0, gy - 1) * gx + nx.clamp(0, gx - 1))
                j = lookup[key]
                valid_nb = inb & (j >= 0)
                j_safe = j.clamp_min(0)
                valid_nb = valid_nb & valid.gather(0, j_safe)
                if own_valid is not None:
                    valid_nb = valid_nb & own.gather(0, j_safe)
                    ctx[bi] |= valid_nb
                nb = out[bi].index_select(0, j_safe)
                nb = nb * valid_nb.to(nb.dtype).unsqueeze(-1)
                if self.mode == "conv":
                    delta = delta + nb * self.weight[weight_idx].unsqueeze(0)
                else:
                    delta = delta + nb
                norm = norm + valid_nb.to(norm.dtype).unsqueeze(-1)
                weight_idx += 1

            if self.mode == "mean":
                delta = delta / norm.clamp_min(1.0)
            out[bi] = out[bi] + self.gamma.to(out.dtype) * delta

        out = out * token_mask.unsqueeze(-1).to(out.dtype)
        return out, ctx
