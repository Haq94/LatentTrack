# models/baselines/deep_ensemble.py
from __future__ import annotations

from typing import Callable, Tuple, Optional
import torch
import torch.nn as nn

from utils.general import flatten_time_node, unflatten_time_node


LOGVAR_CLAMP_MIN = -16
LOGVAR_CLAMP_MAX = 6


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
        # if M < 1:
        #     raise ValueError(f"M must be >= 1, got {M}")
        self.M = int(M)
        self.members = nn.ModuleList([base_ctor() for _ in range(self.M)])

    def forward(self, x: torch.Tensor, K: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Grad-enabled ensemble forward (MC-DO compatible).

        Input:
            x: (B,N_t,D_x) or (B,D_x)

        Output:
            mu_samps     : (M, Bflat, D_y)
            logvar_samps : (M, Bflat, D_y)
        """
        # x = _ensure_BND(x)
        B, N_t, D_x = x.shape
        # x_flat = x.reshape(B * N_t, D_x)  # (Bflat, D_x)
        if x.ndim == 3:
            x_flat = flatten_time_node(x)   # B==L, N==N_t
        else:
            x_flat = x

        outs = [m(x_flat) for m in self.members]          # list of (Bflat, 2*D_y)
        out = torch.stack(outs, dim=0)                    # (M, Bflat, 2*D_y)

        D = out.size(-1)
        # if D % 2 != 0:
        #     raise ValueError(f"Expected last dim = 2*D_y, got {tuple(out.shape)}")
        D_y = D // 2

        mu_samps = out[:, :, :D_y]                        # (M, Bflat, D_y)
        logvar_samps = out[:, :, D_y:]                    # (M, Bflat, D_y)
        logvar_samps = logvar_samps.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

        # Unflatten
        mu_samps = unflatten_time_node(mu_samps, L=B, N_t=N_t)              # (M, B, N_t, D_y) 
        logvar_samps = unflatten_time_node(logvar_samps, L=B, N_t=N_t)      # (M, B, N_t, D_y) 

        return mu_samps, logvar_samps

    @torch.no_grad()
    def predict(self, x: torch.Tensor, K: Optional[int] = None):
        x = _ensure_BND(x)
        B, N_t, D_x = x.shape
        # if B != 1:
        #     raise ValueError(f"DeepEnsemble.predict expects online batch B=1, got B={B}")
        mu_samps, logvar_samps = self.forward(x, K=K)  # (M, N_t, D_y) since Bflat=N_t
        logvar_samps = logvar_samps.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)


        return mu_samps, logvar_samps


