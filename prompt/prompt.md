请帮我在当前空项目目录下初始化我的新仓库 `Quality-Aware-3D-VLM`，以开源框架 `TinyLLaVA_Factory` 为底座，移植我旧仓库中验证通过的 `oqpf` 质量感知融合算子，并封装为一个适配 `Qwen2.5-3B` 的多模态连接器（Projector）。

请严格按以下 4 步执行：

### 1. 拉取 `TinyLLaVA_Factory` 工程底座并绑定新远程仓库
- 将 `https://github.com/TinyLLaVA/TinyLLaVA_Factory.git` 克隆/下载到当前目录（移除原有的 `.git` 记录，执行 `git init -b main` 并关联我的新远程仓库 `https://github.com/chackchang/Quality-Aware-3D-VLM`）。

### 2. 移植纯净的 `oqpf/` 核心数学算子包
- 从我的旧项目 `https://github.com/chackchang/OQPF/oqpf/`（确保处于 `none-point-private` 分支）中，仅复制以下 4 个核心文件到当前项目的 `oqpf/` 目录下（不要复制旧数据集、分割头和权重）：
  `__init__.py`、`local_mix.py`、`vae.py`、`quality.py`

### 3. 编写并注册质量感知多模态投影层 `tinyllava/model/connector/oqpf_projector.py`
- 查看 `tinyllava/model/connector/` 下的 `base.py` 和 `__init__.py`（确保导入新文件以触发注册），新建 `tinyllava/model/connector/oqpf_projector.py`，写入以下完整实现（适配 `Qwen2.5-3B` 的 `hidden_size=2048`）：

```python
import torch
import torch.nn as nn
from tinyllava.model.connector.base import BaseConnector
from tinyllava.model.connector import register_connector

from oqpf.local_mix import SparseLocalMix
from oqpf.vae import SharedPrivateVAE


@register_connector("oqpf_gpoe")
class OQPFQualityConnector(BaseConnector):
    """观测质量感知的 gPoE 跨模态融合连接器（适配 TinyLLaVA_Factory + Qwen2.5）。"""

    def __init__(self, config):
        super().__init__(config)
        rgb_dim = getattr(config, "vision_hidden_size", 768)
        pt_dim = getattr(config, "point_hidden_size", 1152)
        llm_dim = getattr(config, "hidden_size", 2048)
        d = getattr(config, "oqpf_hidden_dim", 256)
        latent = getattr(config, "oqpf_latent_dim", 128)
        self.grid_size = getattr(config, "oqpf_grid_size", (24, 24))

        # 模态输入映射与稀疏局部邻域混合
        self.rgb_proj = nn.Linear(rgb_dim, d)
        self.pt_proj = nn.Linear(pt_dim, d)
        self.local_rgb = SparseLocalMix(d, radius=1, mode="conv")
        self.local_pt = SparseLocalMix(d, radius=1, mode="conv")

        # 共享/私有表征解耦
        self.shared_rgb = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU())
        self.private_rgb = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d))
        self.shared_pt = nn.Sequential(nn.Linear(d, d), nn.LayerNorm(d), nn.GELU())
        self.priv_drop = nn.Dropout(p=0.25)

        # 质量感知变分编码器（采用最优动态调制参数）
        self.vae = SharedPrivateVAE(dim=d, latent=latent, hidden=128)
        with torch.no_grad():
            self.vae.var_scale.fill_(2.5)
            self.vae.var_bias.fill_(-2.2)

        # 潜空间解码与温和负偏置私有门控
        self.dec_shared = nn.Sequential(nn.Linear(latent, d), nn.GELU(), nn.Linear(d, d))
        self.priv_gate_rgb = nn.Sequential(
            nn.Linear(latent + d, d // 2),
            nn.GELU(),
            nn.Linear(d // 2, d),
        )
        nn.init.constant_(self.priv_gate_rgb[-1].bias, -0.2)

        # 投影至 Qwen2.5 词向量空间
        self._connector = nn.Sequential(
            nn.LayerNorm(d),
            nn.Linear(d, llm_dim),
            nn.GELU(),
            nn.Linear(llm_dim, llm_dim),
        )
        self.last_aux_out = {}

    def forward(
        self,
        rgb_tokens: torch.Tensor,
        pt_tokens: torch.Tensor | None = None,
        patch_coords: torch.Tensor | None = None,
        token_mask: torch.Tensor | None = None,
        token_has_point: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, n, _ = rgb_tokens.shape
        device = rgb_tokens.device

        if patch_coords is None:
            gy, gx = self.grid_size
            ys, xs = torch.meshgrid(
                torch.arange(gy, device=device),
                torch.arange(gx, device=device),
                indexing="ij",
            )
            patch_coords = torch.stack([ys.flatten(), xs.flatten()], dim=-1).unsqueeze(0).expand(b, -1, -1)
        if token_mask is None:
            token_mask = torch.ones((b, n), dtype=torch.bool, device=device)
        if pt_tokens is None or token_has_point is None:
            pt_tokens = rgb_tokens.new_zeros((b, n, self.pt_proj.in_features))
            token_has_point = torch.zeros((b, n), dtype=torch.bool, device=device)

        x_rgb, _ = self.local_rgb(self.rgb_proj(rgb_tokens), patch_coords, token_mask, self.grid_size)
        x_pt = self.pt_proj(pt_tokens) * token_has_point.unsqueeze(-1).to(pt_tokens.dtype)
        x_pt, has_point_ctx = self.local_pt(
            x_pt, patch_coords, token_mask, self.grid_size, own_valid=token_has_point
        )

        S_I = self.shared_rgb(x_rgb)
        P_I = self.priv_drop(self.private_rgb(x_rgb))
        S_P = self.shared_pt(x_pt)
        vae_out = self.vae(S_I, S_P, x_pt)

        ctx = has_point_ctx.unsqueeze(-1)
        T_I = 1.0 / vae_out["Sigma_I"].clamp(min=1e-6)
        T_P = 1.0 / vae_out["varsigma_P"].clamp(min=1e-6)
        T_P_eff = T_P * ctx

        Lambda = (T_I + T_P_eff).clamp_min(1e-8)
        mu = (T_I * vae_out["mu_I"] + T_P_eff * vae_out["mu_P"]) / Lambda
        Sigma = 1.0 / Lambda
        h = mu + Sigma.sqrt() * torch.randn_like(Sigma) if self.training else mu

        g_I = torch.sigmoid(self.priv_gate_rgb(torch.cat([h, P_I], dim=-1)))
        fused = self.dec_shared(h) + g_I * P_I
        llm_embeds = self._connector(fused)

        self.last_aux_out = {
            **vae_out,
            "T_I": T_I,
            "T_P": T_P,
            "has_point": has_point_ctx,
            "token_mask": token_mask,
            "g_I": g_I,
        }
        return llm_embeds
