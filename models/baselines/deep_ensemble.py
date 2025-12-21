# models/baselines/deep_ensemble.py
from __future__ import annotations

from typing import Callable, Tuple, Optional
import torch
import torch.nn as nn


def _ensure_BND(x: torch.Tensor) -> torch.Tensor:
    if x.ndim == 2:
        return x.unsqueeze(1)
    if x.ndim == 3:
        return x
    raise ValueError(f"Expected 2D or 3D tensor, got {x.shape}")


class DeepEnsemble(nn.Module):
    """
    Deep Ensemble of M independent networks.

    Each member outputs (mu, logvar) concatenated: shape (Bflat, 2*D_y)
    where Bflat = B*N_t if input is (B,N_t,D_x).

    Contract for this repo:
      predict(x, K) -> (mu_samps, logvar_samps) with shape (M, N_t, D_y) for B=1.
    """

    def __init__(self, base_ctor: Callable[[], nn.Module], M: int = 5):
        super().__init__()
        if M < 1:
            raise ValueError(f"M must be >= 1, got {M}")
        self.M = int(M)
        self.members = nn.ModuleList([base_ctor() for _ in range(self.M)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Returns stacked member outputs:
          out: (M, Bflat, 2*D_y)
        """
        x = _ensure_BND(x)
        B, N_t, D_x = x.shape
        x_flat = x.reshape(B * N_t, D_x)
        outs = [m(x_flat) for m in self.members]  # each (Bflat, 2*D_y)
        return torch.stack(outs, dim=0)

    @torch.no_grad()
    def predict(self, x: torch.Tensor,  K: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return per-member Gaussian params for mixture metrics.

        NOTE: K is accepted for API compatibility with eval_regression, but is ignored:
        DeepEnsemble always uses all M members.

        Input:
        x: (B,N_t,D_x) or (B,D_x); in this repo B should be 1.

        Output:
        mu_samps: (M, N_t, D_y)
        logvar_samps: (M, N_t, D_y)
        """
        x = _ensure_BND(x)
        B, N_t, D_x = x.shape
        if B != 1:
            raise ValueError(f"DeepEnsemble.predict expects online batch B=1, got B={B}")

        x_flat = x.reshape(B * N_t, D_x)  # (N_t, D_x) since B=1

        mu_list = []
        logvar_list = []
        for m in self.members:
            out = m(x_flat)  # (N_t, 2*D_y)
            if out.shape[-1] % 2 != 0:
                raise ValueError(f"Expected last dim 2*D_y, got {out.shape}")
            D_y = out.shape[-1] // 2
            mu, logvar = torch.split(out, D_y, dim=-1)  # (N_t,D_y) each
            mu_list.append(mu)
            logvar_list.append(logvar)

        mu_samps = torch.stack(mu_list, dim=0)         # (M, N_t, D_y)
        logvar_samps = torch.stack(logvar_list, dim=0) # (M, N_t, D_y)
        return mu_samps, logvar_samps

