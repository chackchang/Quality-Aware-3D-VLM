"""OCR region-level bidirectional retrieval with dual-quality precision gating.

The module consumes frozen CLIP patch tokens ``F_rgb [B, N, 768]`` and OCR
region features (frozen Qwen ``embed_tokens`` mean-pooled text embeddings,
normalized boxes, PaddleOCR confidence and local visual-clarity statistics) and
appends ``M`` quality-gated OCR tokens to the ``N`` projected visual tokens.
The OCR text embeddings live in the native Qwen LLM embedding space, so the
retrieval branch is attached through a zero-initialized residual:

Key design points
-----------------
* ``w_ocr`` is predicted strictly from pure text-side OCR features
  ``[E_ocr; b_j; q_j]``.  No visual patch feature or visual clarity statistic
  enters this head.
* ``w_vis`` is predicted from visual resolution/clarity statistics and
  region-pooled CLIP features (CLIP features are detached for this head so the
  auxiliary quality loss never updates the frozen vision tower).
* In Step 1 (key-side log bias), Step 2 (relative precision gate ``beta``) and
  Step 3 (master gate) ``w_ocr`` is **detached** from the LM path; ``w_vis`` is
  detached in ``beta``.  Both quality heads are therefore trained only by their
  explicit quality losses (``L_quality`` and ``L_vis_quality``).
* ``M = 0`` (or an all-False mask) is supported without NaN or empty softmax.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .ocr_features import patch_centers


class OCRContextGatedModule(nn.Module):
    def __init__(
        self,
        vision_dim: int = 768,
        ocr_dim: int = 2048,
        vis_stat_dim: int = 2,
        hidden_dim: int = 256,
        llm_dim: int = 2048,
        num_heads: int = 4,
        grid_size: Tuple[int, int] = (24, 24),
        dropout: float = 0.0,
        quality_eps: float = 1e-4,
        init_alpha: float = 0.0,
        spatial_sigma: float = 0.25,
        cross_use_rgb_llm: bool = False,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError(
                f"hidden_dim ({hidden_dim}) must be divisible by num_heads ({num_heads})"
            )
        self.vision_dim = int(vision_dim)
        self.ocr_dim = int(ocr_dim)
        if self.ocr_dim != int(llm_dim):
            raise ValueError(
                "OCR embeddings must be in the native Qwen embedding space: "
                f"ocr_dim ({self.ocr_dim}) must equal llm_dim ({int(llm_dim)})"
            )
        self.vis_stat_dim = int(vis_stat_dim)
        self.hidden_dim = int(hidden_dim)
        self.llm_dim = int(llm_dim)
        self.num_heads = int(num_heads)
        self.head_dim = self.hidden_dim // self.num_heads
        self.grid_h, self.grid_w = int(grid_size[0]), int(grid_size[1])
        self.quality_eps = float(quality_eps)
        self.spatial_sigma = float(spatial_sigma)
        self.cross_use_rgb_llm = bool(cross_use_rgb_llm)
        self.dropout = nn.Dropout(dropout)
        self.attn_dropout = nn.Dropout(dropout)

        # ---- OCR reliability head (strictly text-side inputs) -------------
        ocr_in = self.ocr_dim + 4 + 1  # [E_ocr; b_j; q_j]
        self.ocr_quality_head = nn.Sequential(
            nn.Linear(ocr_in, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, 1),
        )
        self.ocr_token_proj = nn.Sequential(
            nn.Linear(ocr_in, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
        )

        # ---- Step 1: intra-modal quality-guided OCR self-attention --------
        self.q_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.k_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.v_proj = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.self_attn_out = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.self_norm1 = nn.LayerNorm(self.hidden_dim)
        self.self_ffn = nn.Sequential(
            nn.Linear(self.hidden_dim, self.hidden_dim * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
        )
        self.self_norm2 = nn.LayerNorm(self.hidden_dim)
        layout_hidden = max(8, self.hidden_dim // 2)
        self.layout_mlp = nn.Sequential(
            nn.Linear(5, layout_hidden),
            nn.GELU(),
            nn.Linear(layout_hidden, self.num_heads),
        )
        self.gamma_raw = nn.Parameter(torch.zeros(self.num_heads))

        # ---- Step 2: cross-modal relative precision tradeoff --------------
        # By default (False) cross-attention retrieves raw frozen CLIP patch
        # features.  With cross_use_rgb_llm=True the keys/values instead come
        # from the LLM-aligned rgb_llm token stream (Qwen embedding space);
        # the pointwise MLP preserves the 24x24 patch layout so spatial bias
        # remains valid.
        cross_in_dim = self.llm_dim if self.cross_use_rgb_llm else self.vision_dim
        self.q_cross = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.k_cross = nn.Sequential(
            nn.LayerNorm(cross_in_dim), nn.Linear(cross_in_dim, self.hidden_dim)
        )
        self.v_cross = nn.Sequential(
            nn.LayerNorm(cross_in_dim), nn.Linear(cross_in_dim, self.hidden_dim)
        )
        self.cross_out = nn.Linear(self.hidden_dim, self.hidden_dim)
        self.cross_norm = nn.LayerNorm(self.hidden_dim)
        self.spatial_log_scale = nn.Parameter(torch.zeros(self.num_heads))
        self.alpha = nn.Parameter(torch.tensor(float(init_alpha)))

        # ---- Local visual reliability head (visual-side inputs) -----------
        self.vis_pool_proj = nn.Sequential(
            nn.LayerNorm(self.vision_dim), nn.Linear(self.vision_dim, self.hidden_dim)
        )
        self.vis_stat_proj = nn.Linear(self.vis_stat_dim, self.hidden_dim)
        self.vis_quality_head = nn.Sequential(
            nn.Linear(self.hidden_dim * 2, self.hidden_dim),
            nn.LayerNorm(self.hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(self.hidden_dim, 1),
        )

        # ---- Step 3: master quality gate + zero-init LLM residual --------
        # Retrieval features are added to the native Qwen OCR text embedding.
        # The output projection is zero-initialized, so before training the
        # residual is exactly zero: reliable OCR tokens start as authentic Qwen
        # embed_tokens vectors, while unreliable boxes are replaced by the
        # learnable e_unreliable sentinel by the master quality gate.
        self.zero_init_proj = nn.Sequential(
            nn.LayerNorm(self.hidden_dim),
            nn.Linear(self.hidden_dim, self.llm_dim),
            nn.GELU(),
            nn.Linear(self.llm_dim, self.llm_dim),
        )
        nn.init.zeros_(self.zero_init_proj[-1].weight)
        if self.zero_init_proj[-1].bias is not None:
            nn.init.zeros_(self.zero_init_proj[-1].bias)
        self.e_unreliable = nn.Parameter(torch.zeros(1, 1, self.llm_dim))
        self.rgb_llm_proj = nn.Sequential(
            nn.Linear(self.vision_dim, self.llm_dim),
            nn.GELU(),
            nn.Linear(self.llm_dim, self.llm_dim),
        )
        self.last_aux_out = {}
        self.last_cross_attn = None

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _empty_aux(self, batch_size: int, device, n_vision: int):
        empty = torch.zeros((batch_size, 0), dtype=torch.float32, device=device)
        return {
            "w_ocr": empty,
            "w_vis": empty,
            "beta": empty,
            "ocr_mask": torch.zeros((batch_size, 0), dtype=torch.bool, device=device),
            "N_vision": int(n_vision),
        }

    def _region_pool(
        self, rgb_tokens: torch.Tensor, boxes: torch.Tensor, ocr_mask: torch.Tensor
    ) -> torch.Tensor:
        """Gaussian spatial pooling of CLIP patches around each OCR box."""
        b, n, _ = rgb_tokens.shape
        centers = patch_centers(
            self.grid_h, self.grid_w, device=rgb_tokens.device, dtype=rgb_tokens.dtype
        )  # [N, 2]
        cx = (boxes[..., 0] + boxes[..., 2]) * 0.5
        cy = (boxes[..., 1] + boxes[..., 3]) * 0.5
        dx = cx.unsqueeze(-1) - centers[None, None, :, 0]  # [B, M, N]
        dy = cy.unsqueeze(-1) - centers[None, None, :, 1]
        sigma = max(self.spatial_sigma, 1e-3)
        weights = torch.exp(-0.5 * (dx * dx + dy * dy) / (sigma * sigma))
        weights = weights * ocr_mask.unsqueeze(-1).to(weights.dtype)
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.einsum("bmn,bnd->bmd", weights, rgb_tokens)

    def _self_attention(
        self,
        x: torch.Tensor,
        boxes: torch.Tensor,
        w_ocr_sg: torch.Tensor,
        ocr_mask: torch.Tensor,
    ) -> torch.Tensor:
        b, m, d = x.shape
        h, dh = self.num_heads, self.head_dim
        q = self.q_proj(x).view(b, m, h, dh).transpose(1, 2)
        k = self.k_proj(x).view(b, m, h, dh).transpose(1, 2)
        v = self.v_proj(x).view(b, m, h, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)  # [B,H,M,M]

        # 2D relative layout positional bias (query j, key k).
        cx = (boxes[..., 0] + boxes[..., 2]) * 0.5
        cy = (boxes[..., 1] + boxes[..., 3]) * 0.5
        bw = (boxes[..., 2] - boxes[..., 0]).clamp_min(1e-4)
        bh = (boxes[..., 3] - boxes[..., 1]).clamp_min(1e-4)
        dx = cx.unsqueeze(-1) - cx.unsqueeze(-2)
        dy = cy.unsqueeze(-1) - cy.unsqueeze(-2)
        lw = torch.log(bw).unsqueeze(-1) - torch.log(bw).unsqueeze(-2)
        lh = torch.log(bh).unsqueeze(-1) - torch.log(bh).unsqueeze(-2)

        x1 = torch.maximum(boxes[:, :, None, 0], boxes[:, None, :, 0])
        y1 = torch.maximum(boxes[:, :, None, 1], boxes[:, None, :, 1])
        x2 = torch.minimum(boxes[:, :, None, 2], boxes[:, None, :, 2])
        y2 = torch.minimum(boxes[:, :, None, 3], boxes[:, None, :, 3])
        inter = (x2 - x1).clamp_min(0.0) * (y2 - y1).clamp_min(0.0)
        area = (boxes[..., 2] - boxes[..., 0]).clamp_min(0.0) * (
            boxes[..., 3] - boxes[..., 1]
        ).clamp_min(0.0)
        union = area.unsqueeze(-1) + area.unsqueeze(-2) - inter + 1e-6
        iou = inter / union
        layout_feats = torch.stack([dx, dy, lw, lh, iou], dim=-1)  # [B,M,M,5]
        layout_bias = self.layout_mlp(layout_feats).permute(0, 3, 1, 2)
        scores = scores + layout_bias

        # Key-side quality log bias: clear keys are preferred as sources, so a
        # blurry query can be completed by clear boxes while garbage boxes are
        # suppressed for every query. gamma is kept positive via softplus.
        gamma = F.softplus(self.gamma_raw).view(1, h, 1, 1)
        log_w = torch.log(w_ocr_sg.clamp_min(self.quality_eps))  # [B,M]
        scores = scores + gamma * log_w[:, None, None, :]

        # Padding mask with a safe diagonal for invalid query rows (their
        # output is zeroed afterwards; this prevents softmax(-inf) -> NaN).
        valid_k = ocr_mask[:, None, None, :]
        query_valid = ocr_mask[:, None, :, None]
        diag = torch.eye(m, dtype=torch.bool, device=x.device).view(1, 1, m, m)
        safe_k = valid_k | ((~query_valid) & diag)
        neg = torch.finfo(scores.dtype).min
        scores = scores.masked_fill(~safe_k, neg)
        attn = torch.softmax(scores, dim=-1)
        attn = attn * query_valid.to(attn.dtype)
        attn = self.attn_dropout(attn)

        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, m, d)
        out = self.self_attn_out(out)
        x = self.self_norm1(x + self.dropout(out))
        x = self.self_norm2(x + self.self_ffn(x))
        return x * ocr_mask.unsqueeze(-1).to(x.dtype)

    def _cross_attention(
        self,
        h1: torch.Tensor,
        rgb_tokens: torch.Tensor,
        boxes: torch.Tensor,
        ocr_mask: torch.Tensor,
    ) -> torch.Tensor:
        # ``rgb_tokens`` here is either raw CLIP patch tokens or rgb_llm
        # tokens depending on ``cross_use_rgb_llm``; both keep [B, N, C].
        b, m, d = h1.shape
        n = rgb_tokens.shape[1]
        h, dh = self.num_heads, self.head_dim
        q = self.q_cross(h1).view(b, m, h, dh).transpose(1, 2)
        k = self.k_cross(rgb_tokens).view(b, n, h, dh).transpose(1, 2)
        v = self.v_cross(rgb_tokens).view(b, n, h, dh).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(dh)

        centers = patch_centers(
            self.grid_h, self.grid_w, device=rgb_tokens.device, dtype=rgb_tokens.dtype
        )
        cx = (boxes[..., 0] + boxes[..., 2]) * 0.5
        cy = (boxes[..., 1] + boxes[..., 3]) * 0.5
        sigma = max(self.spatial_sigma, 1e-3)
        dx = (cx.unsqueeze(-1) - centers[None, None, :, 0]) / sigma
        dy = (cy.unsqueeze(-1) - centers[None, None, :, 1]) / sigma
        d2 = (dx * dx + dy * dy).unsqueeze(1)  # [B,1,M,N]
        scale = torch.exp(self.spatial_log_scale).view(1, h, 1, 1)
        scores = scores - 0.5 * scale * d2

        attn = torch.softmax(scores, dim=-1)
        attn = self.attn_dropout(attn)
        self.last_cross_attn = attn.detach()
        out = torch.matmul(attn, v).transpose(1, 2).reshape(b, m, d)
        out = self.cross_out(out)
        out = self.cross_norm(out)
        return out * ocr_mask.unsqueeze(-1).to(out.dtype)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------
    def forward(
        self,
        rgb_tokens: torch.Tensor,
        ocr_embeds: Optional[torch.Tensor] = None,
        ocr_boxes: Optional[torch.Tensor] = None,
        ocr_conf: Optional[torch.Tensor] = None,
        ocr_vis_stats: Optional[torch.Tensor] = None,
        ocr_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        b, n, _ = rgb_tokens.shape
        if n != self.grid_h * self.grid_w:
            raise ValueError(
                f"expected {self.grid_h * self.grid_w} visual tokens for grid "
                f"{(self.grid_h, self.grid_w)}, got {n}"
            )
        device = rgb_tokens.device
        dtype = rgb_tokens.dtype

        if ocr_embeds is None:
            self.last_cross_attn = None
            self.last_aux_out = self._empty_aux(b, device, n)
            return self.rgb_llm_proj(rgb_tokens)

        m = int(ocr_embeds.shape[1])
        if m == 0:
            self.last_cross_attn = None
            self.last_aux_out = self._empty_aux(b, device, n)
            return self.rgb_llm_proj(rgb_tokens)

        if ocr_boxes is None:
            ocr_boxes = ocr_embeds.new_zeros((b, m, 4))
        if ocr_conf is None:
            ocr_conf = ocr_embeds.new_zeros((b, m, 1))
        if ocr_vis_stats is None:
            ocr_vis_stats = ocr_embeds.new_zeros((b, m, self.vis_stat_dim))
        if ocr_mask is None:
            ocr_mask = torch.ones((b, m), dtype=torch.bool, device=device)
        if ocr_boxes.shape != (b, m, 4):
            raise ValueError(
                f"ocr_boxes must be [{b}, {m}, 4], got {tuple(ocr_boxes.shape)}"
            )
        if ocr_conf.shape != (b, m, 1):
            raise ValueError(
                f"ocr_conf must be [{b}, {m}, 1], got {tuple(ocr_conf.shape)}"
            )
        if ocr_vis_stats.shape != (b, m, self.vis_stat_dim):
            raise ValueError(
                f"ocr_vis_stats must be [{b}, {m}, {self.vis_stat_dim}], "
                f"got {tuple(ocr_vis_stats.shape)}"
            )
        if ocr_mask.shape != (b, m):
            raise ValueError(
                f"ocr_mask must be [{b}, {m}], got {tuple(ocr_mask.shape)}"
            )

        ocr_embeds = ocr_embeds.to(dtype)
        ocr_boxes = ocr_boxes.to(dtype).clamp(0.0, 1.0)
        ocr_conf = ocr_conf.to(dtype).clamp(0.0, 1.0)
        ocr_vis_stats = ocr_vis_stats.to(dtype)
        ocr_mask = ocr_mask.to(device=device, dtype=torch.bool)
        mask_f = ocr_mask.unsqueeze(-1).to(dtype)

        # ---- Dual-quality heads ------------------------------------------
        # OCR reliability: pure text-side features only.
        u_ocr = torch.cat([ocr_embeds, ocr_boxes, ocr_conf], dim=-1)  # [B,M,2053]
        w_ocr = torch.sigmoid(self.ocr_quality_head(u_ocr).squeeze(-1))  # [B,M]
        w_ocr = w_ocr.clamp(self.quality_eps, 1.0 - self.quality_eps)

        # Local visual reliability: visual stats + region-pooled CLIP features.
        region_feats = self._region_pool(
            rgb_tokens.detach(), ocr_boxes, ocr_mask
        )
        vis_in = torch.cat(
            [self.vis_pool_proj(region_feats), self.vis_stat_proj(ocr_vis_stats)],
            dim=-1,
        )
        w_vis = torch.sigmoid(self.vis_quality_head(vis_in).squeeze(-1))  # [B,M]
        w_vis = w_vis.clamp(self.quality_eps, 1.0 - self.quality_eps)

        # ---- Step 1: intra-modal quality-guided self-attention -----------
        x_ocr = self.ocr_token_proj(u_ocr)
        h1 = self._self_attention(x_ocr, ocr_boxes, w_ocr.detach(), ocr_mask)

        # Project RGB patch tokens once; the frozen/pretrained rgb_llm stream
        # is used for cross retrieval when cross_use_rgb_llm=True and always
        # supplies the LLM-space RGB tokens for the final concatenation.
        rgb_llm = self.rgb_llm_proj(rgb_tokens)  # [B,N,llm_dim]

        # ---- Step 2: relative precision gated visual retrieval -----------
        cross_tokens = rgb_llm if self.cross_use_rgb_llm else rgb_tokens
        cross = self._cross_attention(h1, cross_tokens, ocr_boxes, ocr_mask)
        w_vis_sg = w_vis.detach()
        w_ocr_sg = w_ocr.detach()
        beta = (
            torch.tanh(self.alpha)
            * w_vis_sg
            / (w_vis_sg + w_ocr_sg + self.quality_eps)
        )  # [B,M]
        h2 = h1 + beta.unsqueeze(-1) * cross
        h2 = h2 * mask_f

        # ---- Step 3: master quality gate + LLM dimension alignment --------
        # Zero-init residual: at step 0 zero_init_proj(h2) == 0, so z equals the
        # untouched Qwen embed_tokens mean-pooled OCR vector. Retrieval context
        # is added on top as training progresses.
        z = ocr_embeds + self.zero_init_proj(h2)  # [B,M,llm_dim]
        w_ocr_gate = w_ocr.detach().unsqueeze(-1)  # [B,M,1]
        z_gated = w_ocr_gate * z + (1.0 - w_ocr_gate) * self.e_unreliable
        z_gated = z_gated * mask_f

        out = torch.cat([rgb_llm, z_gated], dim=1)  # [B,N+M,llm_dim]

        self.last_aux_out = {
            "w_ocr": w_ocr,
            "w_vis": w_vis,
            "beta": beta.detach(),
            "ocr_mask": ocr_mask,
            "N_vision": int(n),
            "cross_attn": self.last_cross_attn,
        }
        return out
