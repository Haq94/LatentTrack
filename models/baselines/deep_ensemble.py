# models/baselines/deep_ensemble.py

from __future__ import annotations

from typing import Callable, Tuple
import math

import torch
import torch.nn as nn


class DeepEnsemble(nn.Module):
    """
    Standard Deep Ensemble of M independently initialized networks.

    Assumes each member outputs Gaussian head params:
        out = [mu, logvar] with shape (B, 2*y_dim)

    Exposes:
      - forward(x) -> (M, B, 2*y_dim)
      - predict(x) -> (mean_y, var_y) each (B, y_dim) using mixture-of-Gaussians moment matching
      - nll_loss(x, y) -> scalar: average per-member Gaussian NLL (recommended training objective)
    """

    def __init__(self, base_ctor: Callable[[], nn.Module], M: int = 5):
        super().__init__()
        self.members = nn.ModuleList([base_ctor() for _ in range(M)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        preds = [m(x) for m in self.members]
        return torch.stack(preds, dim=0)  # (M, B, 2*y_dim)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Predictive mean/variance for y under a uniform mixture of Gaussians:
            p(y|x) = 1/M sum_m N(y; mu_m, var_m)

        mean = E_m[mu_m]
        var  = E_m[var_m] + Var_m(mu_m)
        """
        out = self.forward(x)  # (M, B, 2*y_dim)
        D = out.size(-1)
        if D % 2 != 0:
            raise ValueError(f"Expected last dim = 2*y_dim (mu, logvar). Got {out.shape}")

        y_dim = D // 2
        mu = out[:, :, :y_dim]          # (M, B, y_dim)
        logvar = out[:, :, y_dim:]      # (M, B, y_dim)
        var_ale = torch.exp(logvar)     # (M, B, y_dim)

        mean = mu.mean(dim=0)                         # (B, y_dim)
        var_epi = mu.var(dim=0, unbiased=False)       # (B, y_dim)
        var = var_ale.mean(dim=0) + var_epi           # (B, y_dim)
        
        return mu, var_ale

    def nll_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """
        Average per-member Gaussian negative log-likelihood.

        If y has shape (B,) it will be reshaped to (B,1).
        """
        if y.dim() == 1:
            y = y.unsqueeze(-1)

        losses = []
        for m in self.members:
            out = m(x)  # (B, 2*y_dim)
            D = out.size(-1)
            if D % 2 != 0:
                raise ValueError(f"Member output last dim must be 2*y_dim. Got {out.shape}")

            y_dim = D // 2
            mu = out[:, :y_dim]
            logvar = out[:, y_dim:]
            var = torch.exp(logvar)

            nll = 0.5 * (math.log(2.0 * math.pi) + logvar + (y - mu).pow(2) / var)
            losses.append(nll.mean())

        return torch.stack(losses).mean()
