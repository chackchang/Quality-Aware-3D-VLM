"""Plain MLP-concat baseline connector for the 3D ablation.

Structurally aligned with :class:`OQPFQualityConnector` (same input arguments,
same ``_connector`` attribute used by ``load_model``), but it simply projects
each modality, concatenates and applies an MLP. It has **no** quality
modelling: the point stream is used as-is whenever a point token exists.

Register name: ``mlp_3d``.
"""

from typing import Optional

import torch
import torch.nn as nn

from tinyllava.model.connector.base import Connector
from tinyllava.model.connector import register_connector


@register_connector("mlp_3d")
class MLPConcatConnector(Connector):
    """Early-fusion RGB + point baseline for `oqpf_gpoe` ablations."""

    accepts_3d = True

    def __init__(self, config):
        super().__init__(config)
        rgb_dim = getattr(config, "vision_hidden_size", 768)
        pt_dim = getattr(config, "point_hidden_size", 1152)
        llm_dim = getattr(config, "hidden_size", 2048)
        d = getattr(config, "mlp3d_hidden_dim", getattr(config, "oqpf_hidden_dim", 256))

        self.rgb_proj = nn.Linear(rgb_dim, d)
        self.pt_proj = nn.Linear(pt_dim, d)
        self._connector = nn.Sequential(
            nn.LayerNorm(2 * d),
            nn.Linear(2 * d, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )
        self.last_aux_out = {}

    def forward(
        self,
        rgb_tokens: torch.Tensor,
        pt_tokens: Optional[torch.Tensor] = None,
        patch_coords: Optional[torch.Tensor] = None,
        token_mask: Optional[torch.Tensor] = None,
        token_has_point: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, n, _ = rgb_tokens.shape
        if pt_tokens is None:
            pt_tokens = rgb_tokens.new_zeros((b, n, self.pt_proj.in_features))
            token_has_point = torch.zeros((b, n), dtype=torch.bool, device=rgb_tokens.device)
        if token_has_point is None:
            token_has_point = torch.ones((b, n), dtype=torch.bool, device=rgb_tokens.device)
        if token_mask is None:
            token_mask = torch.ones((b, n), dtype=torch.bool, device=rgb_tokens.device)

        x_pt = self.pt_proj(pt_tokens.to(rgb_tokens.dtype))
        x_pt = x_pt * token_has_point.unsqueeze(-1).to(x_pt.dtype)
        fused = torch.cat([self.rgb_proj(rgb_tokens), x_pt], dim=-1)
        llm_embeds = self._connector(fused)

        self.last_aux_out = {
            "has_point": token_has_point,
            "token_mask": token_mask,
        }
        return llm_embeds