"""OCR region context connector for TinyLLaVA (Qwen2.5-3B).

Register name: ``ocr_context``.

The connector wraps :class:`oqpf.ocr_context.OCRContextGatedModule`, projects
the 576 frozen CLIP patch tokens to the LLM embedding width and concatenates
the ``M`` quality-gated OCR tokens: ``[B, 576 + M, 2048]``.  No 24x24 grid
remapping, VAE or gPoE fusion is performed.
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from tinyllava.model.connector.base import Connector
from tinyllava.model.connector import register_connector

from oqpf.ocr_context import OCRContextGatedModule


@register_connector("ocr_context")
class OCRContextConnector(Connector):
    """OCR region-level bidirectional retrieval + dual-quality gate connector."""

    accepts_ocr = True

    def __init__(self, config):
        super().__init__(config)
        vision_dim = getattr(config, "vision_hidden_size", 768) or 768
        ocr_dim = getattr(config, "ocr_embed_dim", 2048)
        vis_stat_dim = getattr(config, "ocr_vis_stat_dim", 2)
        hidden_dim = getattr(config, "ocr_hidden_dim", 256)
        llm_dim = getattr(config, "hidden_size", 2048)
        num_heads = getattr(config, "ocr_num_heads", 4)
        grid = getattr(config, "ocr_grid_size", (24, 24))
        if isinstance(grid, str):
            grid = tuple(int(p) for p in grid.lower().replace("x", ",").split(","))
        grid = (int(grid[0]), int(grid[1]))
        cross_use_rgb_llm = bool(
            getattr(config, "ocr_cross_use_rgb_llm", False)
        )
        self.vision_dim = vision_dim
        self.ocr_dim = ocr_dim
        self.vis_stat_dim = vis_stat_dim
        self.grid_size = grid
        self.cross_use_rgb_llm = cross_use_rgb_llm

        # The base Connector.load_model expects a `_connector` module.
        self._connector = OCRContextGatedModule(
            vision_dim=vision_dim,
            ocr_dim=ocr_dim,
            vis_stat_dim=vis_stat_dim,
            hidden_dim=hidden_dim,
            llm_dim=llm_dim,
            num_heads=num_heads,
            grid_size=grid,
            cross_use_rgb_llm=cross_use_rgb_llm,
        )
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
        out = self._connector(
            rgb_tokens,
            ocr_embeds=ocr_embeds,
            ocr_boxes=ocr_boxes,
            ocr_conf=ocr_conf,
            ocr_vis_stats=ocr_vis_stats,
            ocr_mask=ocr_mask,
        )
        self.last_aux_out = self._connector.last_aux_out
        return out
