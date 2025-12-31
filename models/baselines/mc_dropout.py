# models/baselines/mc_dropout.py

from __future__ import annotations
from typing import Tuple
import torch
import torch.nn as nn

from utils.general import flatten_time_node, unflatten_time_node

LOGVAR_CLAMP_MIN = -16
LOGVAR_CLAMP_MAX = 6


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
        # Accept (B,N,D) or (B,D); return (Bflat, 2*D_y)
        if x.ndim == 3:
            B, N, Dx = x.shape
            x2d = flatten_time_node(x)   # B==L, N==N_t
        elif x.ndim == 2:
            x2d = x
        else:
            raise ValueError(f"x must be (B,D) or (B,N,D), got {x.shape}")

        out = self.base(x2d)  # (Bflat, 2*D_y)
        # assert out.ndim == 2, f"base(x2d) must return (Bflat,2*D_y), got {out.shape}"
        # assert out.shape[0] == x2d.shape[0], f"row mismatch: out {out.shape} vs x2d {x2d.shape}"
        # assert out.shape[1] % 2 == 0, f"last dim must be 2*D_y, got {out.shape}"
        return out

    def forward(self, x: torch.Tensor, K: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Grad-enabled MC forward.

        Input:
        x: (Bflat, D_x)   (for online set-at-time, Bflat=N_t)

        Output:
        mu_samps     : (K, Bflat, D_y)
        logvar_samps : (K, Bflat, D_y)
        """
        # K = int(K)
        # if K < 1:
        #     raise ValueError(f"K must be >= 1, got {K}")
        B, N_t, Dx = x.shape
        preds = [self._forward_single(x) for _ in range(K)]             # list of (Bflat, 2*D_y)
        out = torch.stack(preds, dim=0)                                 # (K, Bflat, 2*D_y)

        D = out.size(-1)
        # if D % 2 != 0:
        #     raise ValueError(f"Expected last dim = 2*D_y, got {tuple(out.shape)}")
        D_y = D // 2

        mu_samps = out[:,:,:D_y]                                       # (K, Bflat, D_y)
        logvar_samps = out[:,:,D_y:]                                   # (K, Bflat, D_y)
        logvar_samps = logvar_samps.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

        # Unflatten
        mu_samps = unflatten_time_node(mu_samps, L=B, N_t=N_t)              # (K, B, N_t, D_y) 
        logvar_samps = unflatten_time_node(logvar_samps, L=B, N_t=N_t)      # (K, B, N_t, D_y) 
        return mu_samps, logvar_samps

    @torch.no_grad()
    def _predict_single(self, x: torch.Tensor) -> torch.Tensor:
        # Accept (B,N,D) or (B,D); return (Bflat, 2*D_y)
        if x.ndim == 3:
            B, N, Dx = x.shape
            x2d = flatten_time_node(x)   # B==L, N==N_t
        elif x.ndim == 2:
            x2d = x
        else:
            raise ValueError(f"x must be (B,D) or (B,N,D), got {x.shape}")

        out = self.base(x2d)
        # assert out.ndim == 2 and out.shape[0] == x2d.shape[0]
        # assert out.shape[1] % 2 == 0
        return out

    @torch.no_grad()
    def predict(self, x: torch.Tensor, K: int = 30) -> Tuple[torch.Tensor, torch.Tensor]:
        was_training = self.base.training
        B, N_t, Dx = x.shape
        try:
            self.base.train()  # keep dropout active
            preds = [self._predict_single(x) for _ in range(int(K))]
        finally:
            self.base.train(was_training)  # restore

        out = torch.stack(preds, dim=0)  # (K, Bflat, 2*D_y)
        D_y = out.shape[-1] // 2

        mu_samps = out[:, :, :D_y]
        logvar_samps = out[:, :, D_y:]
        logvar_samps = logvar_samps.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

        # Unflatten
        mu_samps = unflatten_time_node(mu_samps, L=B, N_t=N_t)              # (K, B, N_t, D_y) 
        logvar_samps = unflatten_time_node(logvar_samps, L=B, N_t=N_t)      # (K, B, N_t, D_y) 
        return mu_samps, logvar_samps


