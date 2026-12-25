"""Plain MLP-concat OCR baseline connector (Table 1 ablation).

Structurally aligned with :class:`OCRContextConnector` (same OCR input
arguments and concatenated ``[N + M, llm_dim]`` output shape) but with **no**
quality modelling, retrieval attention or gating: OCR features are projected
as-is whenever a box exists.

Register name: ``mlp_ocr``.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from tinyllava.model.connector.base import Connector
from tinyllava.model.connector import register_connector


@register_connector("mlp_ocr")
class MLPORCConnector(Connector):
    """Early-fusion RGB + OCR MLP baseline for ``ocr_context`` ablations."""

    accepts_ocr = True

    def __init__(self, config):
        super().__init__(config)
        vision_dim = getattr(config, "vision_hidden_size", 768) or 768
        ocr_dim = getattr(config, "ocr_embed_dim", 2048)
        vis_stat_dim = getattr(config, "ocr_vis_stat_dim", 2)
        llm_dim = getattr(config, "hidden_size", 2048)
        ocr_in = ocr_dim + 4 + 1 + vis_stat_dim

        rgb_llm = nn.Sequential(
            nn.LayerNorm(vision_dim),
            nn.Linear(vision_dim, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )
        ocr_llm = nn.Sequential(
            nn.LayerNorm(ocr_in),
            nn.Linear(ocr_in, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )
        self._connector = nn.ModuleList([rgb_llm, ocr_llm])
        self.vision_dim = vision_dim
        self.ocr_dim = ocr_dim
        self.vis_stat_dim = vis_stat_dim
        self.last_aux_out = {}

    def forward(
        self,
        rgb_tokens: torch.Tensor,
        ocr_embeds: Optional[torch.Tensor] = None,
        ocr_boxes: Optional[torch.Tensor] = None,
        ocr_conf: Optional[torch.Tensor] = None,
        ocr_vis_stats: Optional[torch.Tensor] = None,
        ocr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        rgb_llm, ocr_llm = self._connector[0], self._connector[1]
        b, n, _ = rgb_tokens.shape
        device, dtype = rgb_tokens.device, rgb_tokens.dtype
        rgb_out = rgb_llm(rgb_tokens)

        if ocr_embeds is None:
            self.last_aux_out = {
                "w_ocr": torch.zeros((b, 0), dtype=torch.float32, device=device),
                "w_vis": torch.zeros((b, 0), dtype=torch.float32, device=device),
                "ocr_mask": torch.zeros((b, 0), dtype=torch.bool, device=device),
                "quality_estimated": False,
                "N_vision": int(n),
            }
            return rgb_out

        m = int(ocr_embeds.shape[1])
        if m == 0:
            self.last_aux_out = {
                "w_ocr": torch.zeros((b, 0), dtype=torch.float32, device=device),
                "w_vis": torch.zeros((b, 0), dtype=torch.float32, device=device),
                "ocr_mask": torch.zeros((b, 0), dtype=torch.bool, device=device),
                "quality_estimated": False,
                "N_vision": int(n),
            }
            return rgb_out

        if ocr_boxes is None:
            ocr_boxes = ocr_embeds.new_zeros((b, m, 4))
        if ocr_conf is None:
            ocr_conf = ocr_embeds.new_zeros((b, m, 1))
        if ocr_vis_stats is None:
            ocr_vis_stats = ocr_embeds.new_zeros((b, m, self.vis_stat_dim))
        if ocr_mask is None:
            ocr_mask = torch.ones((b, m), dtype=torch.bool, device=device)
        ocr_mask = ocr_mask.to(device=device, dtype=torch.bool)

        u_ocr = torch.cat(
            [
                ocr_embeds.to(dtype),
                ocr_boxes.to(dtype).clamp(0.0, 1.0),
                ocr_conf.to(dtype).clamp(0.0, 1.0),
                ocr_vis_stats.to(dtype),
            ],
            dim=-1,
        )
        ocr_out = ocr_llm(u_ocr) * ocr_mask.unsqueeze(-1).to(dtype)
        out = torch.cat([rgb_out, ocr_out], dim=1)

        # Raw PaddleOCR confidence is exposed as a reference "w_ocr" for the
        # Table-1 column; it is NOT a learned reliability estimate.
        w_ocr = ocr_conf.to(dtype).squeeze(-1)
        w_vis = (
            ocr_vis_stats.to(dtype)[..., 0]
            if self.vis_stat_dim >= 1
            else torch.ones_like(w_ocr)
        )
        self.last_aux_out = {
            "w_ocr": w_ocr,
            "w_vis": w_vis,
            "ocr_mask": ocr_mask,
            "quality_estimated": False,
            "N_vision": int(n),
        }
        return out
