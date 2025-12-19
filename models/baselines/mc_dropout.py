# models/baselines/mc_dropout.py

from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn


class MCDropoutNet(nn.Module):
    """
    Wrapper that forces dropout to stay active at test time and provides MC sampling.

    Assumes the base network outputs Gaussian head params:
        out = [mu, logvar] with shape (B, 2*y_dim)

    Exposes:
      - forward(x) -> (B, 2*y_dim)
      - sample_predict(x, K) -> (K, B, 2*y_dim)
      - predict(x, K) -> (mean_y, var_y) each (B, y_dim) using mixture-of-Gaussians moment matching
      - nll_loss(x, y) -> scalar Gaussian NLL for training the base
    """

    def __init__(self, base: nn.Module, p: float = 0.1):
        super().__init__()
        self.base = base
        self.p = p
        self._set_dropout_p(self.base, p)

    @staticmethod
    def _set_dropout_p(module: nn.Module, p: float):
        for m in module.modules():
            if isinstance(m, nn.Dropout):
                m.p = p

    def _forward_single(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x).squeeze()

    def forward(self, x: torch.Tensor, K: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Grad-enabled MC forward.

        Input:
        x: (Bflat, D_x)   (for online set-at-time, Bflat=N_t)

        Output:
        mu_samps     : (K, Bflat, D_y)
        logvar_samps : (K, Bflat, D_y)
        """
        K = int(K)
        if K < 1:
            raise ValueError(f"K must be >= 1, got {K}")

        preds = [self._forward_single(x) for _ in range(K)]             # list of (Bflat, 2*D_y)
        out = torch.stack(preds, dim=0)                                 # (K, Bflat, 2*D_y)

        D2 = out.size(-1)
        if D2 % 2 != 0:
            raise ValueError(f"Expected last dim = 2*D_y, got {tuple(out.shape)}")
        D_y = D2 // 2

        mu_samps = out[:,:,:D_y]                                       # (K, Bflat, D_y)
        logvar_samps = out[:,:,D_y:]                                   # (K, Bflat, D_y)
        return mu_samps, logvar_samps

    @torch.no_grad()
    def _predict_single(self, x: torch.Tensor, K: int = 10) -> torch.Tensor:
        # keep dropout active during sampling
        self.base.train()
        return self.base(x).squeeze()                                   # (Bflat, D_y)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, K: int = 30) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Treat the K stochastic forward passes as a uniform mixture of Gaussians:
            p(y|x) ≈ 1/K Σ_k N(y; mu_k, var_k)

        mean = E_k[mu_k]
        var  = E_k[var_k] + Var_k(mu_k)
        """
        preds = [self._predict_single(x) for _ in range(K)]             # list of (Bflat, 2*D_y)
        out = torch.stack(preds, dim=0)                                 # (K, Bflat, 2*D_y)
        D = out.shape[-1]
        if D % 2 != 0:
            raise ValueError(f"Expected last dim = 2*y_dim (mu, logvar). Got {out.shape}")

        D_y = D // 2
        mu = out[:, :, :D_y]           # (K, B, y_dim)
        logvar = out[:, :, D_y:]       # (K, B, y_dim)

        return mu, logvar

    # def nll_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    #     """
    #     Train the base network with Gaussian NLL on a single (dropout-enabled) forward pass.

    #     If y has shape (B,) it will be reshaped to (B,1).
    #     """
    #     if y.dim() == 1:
    #         y = y.unsqueeze(-1)

    #     out = self.base(x)  # (B, 2*y_dim)
    #     D = out.size(-1)
    #     if D % 2 != 0:
    #         raise ValueError(f"Base output last dim must be 2*y_dim. Got {out.shape}")

    #     y_dim = D // 2
    #     mu = out[:, :y_dim]
    #     logvar = out[:, y_dim:]
    #     var = torch.exp(logvar)

    #     nll = 0.5 * (math.log(2.0 * math.pi) + logvar + (y - mu).pow(2) / var)
    #     return nll.mean()

