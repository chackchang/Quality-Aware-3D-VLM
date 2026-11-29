"""Shared-feature VAE for OQ-PF.

The structure follows the shared/private multimodal VAE of Martens & Yau
(https://github.com/kasparmartens/shared-private-multimodalVAE):

* each modality owns its own encoder and decoder;
* the encoder produces a Gaussian posterior;
* the decoder reconstructs that modality's feature from the posterior mean.

In OQ-PF the VAE acts on the *shared* feature only. Private features stay
deterministic in `native_fusion.py` and are never passed through a VAE, matching the
method's shared/private split.

The image posterior predicts a diagonal variance, following the reference
parameterization ``Normal(mu, softplus(log_sigma))``. The point posterior
predicts the mean only; its scalar variance is set by the quality predicted
from the projected point feature, ``softplus(a*s_hat+b)``.

Encoder and decoder follow the reference's two-layer MLP:

    encoder: Linear(d, hidden) -> LeakyReLU -> Linear(hidden, 2*latent)
    decoder: Linear(latent, hidden) -> LeakyReLU -> Linear(hidden, d)

with ``hidden=128`` by default. The point posterior encoder outputs ``latent``
instead of ``2*latent`` because its variance comes from quality.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def mlp(cin: int, cout: int, hidden: int = 128) -> nn.Sequential:
    """Two-layer MLP with LeakyReLU, matching the reference VAE builders."""
    return nn.Sequential(
        nn.Linear(cin, hidden),
        nn.LeakyReLU(),
        nn.Linear(hidden, cout),
    )


class SharedVAE(nn.Module):
    """Encoder + decoder for one modality's shared feature.

    Parameters
    ----------
    dim : int
        Shared-feature width ``d``.
    latent : int
        Latent width ``m``.
    variance : {"free", "quality"}
        ``"free"`` predicts a diagonal variance like the reference VAE.
        ``"quality"`` predicts the mean only and takes the scalar variance from
        the predicted quality score.
    hidden : int
        Width of the two-layer encoder/decoder MLPs (reference default: 128).
    """

    def __init__(
        self, dim: int, latent: int, variance: str = "free", hidden: int = 128
    ):
        super().__init__()
        if variance not in ("free", "quality"):
            raise ValueError(f"variance must be 'free' or 'quality', got {variance}")
        self.variance = variance
        self.latent = latent
        self.hidden = hidden

        if variance == "free":
            # Encoder output split into mu and log_sigma, as in the reference.
            self.encoder = mlp(dim, 2 * latent, hidden)
        else:
            # Mean-only encoder; variance is quality-derived.
            self.encoder = mlp(dim, latent, hidden)
            self.quality_head = mlp(dim, 1, hidden)
            self.var_scale = nn.Parameter(torch.tensor(2.5))
            self.var_bias = nn.Parameter(torch.tensor(-2.2))

        self.rec_head = mlp(latent, dim, hidden)

    def encode(
        self,
        shared: torch.Tensor,
        quality_feature: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Return ``(mu, sigma, s_hat)``.

        ``s_hat`` is None for the free-variance modality.
        """
        if self.variance == "free":
            out = self.encoder(shared)
            mu, log_sigma = torch.split(out, self.latent, dim=-1)
            return mu, F.softplus(log_sigma), None

        if quality_feature is None:
            raise ValueError("quality-feature modality needs `quality_feature`")
        mu = self.encoder(shared)
        s_hat = self.quality_head(quality_feature)
        sigma = F.softplus(self.var_scale * s_hat + self.var_bias)
        return mu, sigma, s_hat

    def reconstruct(self, mu: torch.Tensor) -> torch.Tensor:
        return self.rec_head(mu)

    @staticmethod
    def reparameterize(
        mu: torch.Tensor, sigma: torch.Tensor, sample: bool = True
    ) -> torch.Tensor:
        if not sample:
            return mu
        return mu + sigma.sqrt() * torch.randn_like(sigma)

    @staticmethod
    def kl(mu: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
        """KL to the standard normal prior, averaged over the batch."""
        return 0.5 * (sigma + mu.pow(2) - sigma.log() - 1.0).sum(-1).mean()


class SharedPrivateVAE(nn.Module):
    """Two per-modality shared-feature VAEs.

    The private stream is deliberately not part of this module: it is
    deterministic and lives in `native_fusion.py`.
    """

    def __init__(self, dim: int, latent: int, hidden: int = 128):
        super().__init__()
        self.image = SharedVAE(dim, latent, variance="free", hidden=hidden)
        self.point = SharedVAE(dim, latent, variance="quality", hidden=hidden)

    def forward(
        self,
        S_I: torch.Tensor,
        S_P: torch.Tensor,
        x_pt: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Encode both shared features and reconstruct them from their means.

        ``x_pt`` is the projected point feature used to predict the quality
        score; the point variance is derived from it.
        """
        mu_I, Sigma_I, _ = self.image.encode(S_I)
        mu_P, varsigma_P, s_hat = self.point.encode(
            S_P, quality_feature=x_pt
        )
        return {
            "mu_I": mu_I,
            "Sigma_I": Sigma_I,
            "mu_P": mu_P,
            "varsigma_P": varsigma_P,
            "s_hat": s_hat,
            "rec_I": self.image.reconstruct(mu_I),
            "rec_P": self.point.reconstruct(mu_P),
        }
