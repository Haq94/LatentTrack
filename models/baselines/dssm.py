# models/baselines/dssm.py

"""
Deterministic + Stochastic State-Space Model (DSSM) baseline.

RSSM-like:
  r_{t,i} = phi_e([x_{t,i}, y_{t,i}])
  r_t     = mean_i r_{t,i}                  (N_t-aware pooling)
  h_t     = GRU(r_t, h_{t-1})               (deterministic state)

  prior:   p(z_t | h_{t-1})
  post:    q(z_t | h_{t-1}, r_t)
  dec:     p(y_{t,i} | h_t, z_t, x_{t,i})

Training: one-step loss (NLL + beta * KL) with MC over q(z_t).
"""

from typing import Dict, Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.general import flatten_time_node

LOGVAR_CLAMP_MIN = -16
LOGVAR_CLAMP_MAX = 6


# --------------------------- helpers ---------------------------

def _ensure_BND(x: torch.Tensor) -> torch.Tensor:
    """
    Make x shape (B, N, D). Accepts (B,D) or (B,N,D).
    """
    if x.ndim == 2:
        return x.unsqueeze(1)
    if x.ndim == 3:
        return x
    raise ValueError(f"Expected (B,D) or (B,N,D), got {tuple(x.shape)}")


def _pool_mean_BD(x_bnd: torch.Tensor) -> torch.Tensor:
    """
    Mean-pool over N: (B,N,D) -> (B,D)
    """
    return x_bnd.mean(dim=1)


def diag_normal_kl(mu_q, logvar_q, mu_p, logvar_p, eps: float = 1e-12) -> torch.Tensor:
    """
    KL[ N(mu_q, var_q) || N(mu_p, var_p) ] for diagonal Gaussians.
    Returns tensor shaped like mu_q (e.g., (B,z_dim)).
    """
    var_q = torch.exp(logvar_q).clamp_min(eps)
    var_p = torch.exp(logvar_p).clamp_min(eps)
    return 0.5 * (torch.log(var_p) - torch.log(var_q) + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0)


# --------------------------- model ---------------------------

class DSSM(nn.Module):
    def __init__(
        self,
        x_dim: int,
        y_dim: int,
        h_dim: int = 128,
        z_dim: int = 16,
        e_dim: int = 128,
        hidden_dim: int = 128,
        post_hidden_dim: int = 12,
    ):
        super().__init__()
        self.x_dim = int(x_dim)
        self.y_dim = int(y_dim)
        self.h_dim = int(h_dim)
        self.z_dim = int(z_dim)
        self.e_dim = int(e_dim)
        self.hidden_dim = int(hidden_dim)
        self.post_hidden_dim = int(post_hidden_dim)

        # per-point embedding r_{t,i} = phi_e([x_{t,i}, y_{t,i}])
        self.phi_e = nn.Sequential(
            nn.Linear(self.x_dim + self.y_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, self.e_dim),
            nn.ReLU(),
        )

        # deterministic transition
        self.gru = nn.GRUCell(self.e_dim, self.h_dim)

        # prior p(z_t | h_{t-1})
        self.prior_net = nn.Sequential(
            nn.Linear(self.h_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 2 * self.z_dim),
        )

        # posterior q(z_t | h_{t-1}, r_t)
        self.post_net = nn.Sequential(
            nn.Linear(self.h_dim + self.e_dim, self.post_hidden_dim),
            nn.ReLU(),
            nn.Linear(self.post_hidden_dim, 2 * self.z_dim),
        )

        # decoder p(y_{t,i} | h_t, z_t, x_{t,i})
        self.dec = nn.Sequential(
            nn.Linear(self.h_dim + self.z_dim + self.x_dim, self.hidden_dim),
            nn.ReLU(),
            nn.Linear(self.hidden_dim, 2 * self.y_dim),
        )

    def init_state(self, batch_size: int, device=None, double: bool = True) -> torch.Tensor:
        dtype = torch.float64 if double else torch.float32
        device = device or next(self.parameters()).device
        return torch.zeros(batch_size, self.h_dim, device=device, dtype=dtype)

    def elbo_step(
        self,
        h_prev: torch.Tensor,
        x_t: torch.Tensor,
        y_t: torch.Tensor,
        beta: float = 1.0,
        K: int = 1,
    ):
        """
        N_t-aware one-step loss = NLL + beta * KL.

        If x_t,y_t are (B,N_t,D), we:
          - compute per-point embeddings r_{t,i} = phi_e([x_{t,i}, y_{t,i}])
          - pool: r_t = mean_i r_{t,i} for posterior + GRU update
          - score reconstruction per-point: sum_i log p(y_{t,i} | x_{t,i}, z_t, h_t)
        """
        x_bnd = _ensure_BND(x_t)
        y_bnd = _ensure_BND(y_t)
        B, N_t, D_x = x_bnd.shape
        _, _, D_y = y_bnd.shape

        # flatten points for embedding / decode
        # x_flat = x_bnd.reshape(B * N_t, D_x)  # (B*N_t, D_x)
        # y_flat = y_bnd.reshape(B * N_t, D_y)  # (B*N_t, D_y)
        x_flat = flatten_time_node(x_bnd)
        y_flat = flatten_time_node(y_bnd)

        # per-point embeddings then mean pool: r_t = mean_i r_{t,i}
        r_flat = self.phi_e(torch.cat([x_flat, y_flat], dim=-1))              # (B*N_t, e_dim)
        r_bne = r_flat.reshape(B, N_t, self.e_dim)                            # (B, N_t, e_dim)
        r_t = _pool_mean_BD(r_bne)                                            # (B, e_dim)

        # deterministic update h_t (does NOT depend on z_t in DSSM)
        h_t = self.gru(r_t, h_prev)                                           # (B, h_dim)

        # prior p(z_t | h_{t-1})
        prior_stats = self.prior_net(h_prev)
        mu_p, logvar_p = torch.chunk(prior_stats, 2, dim=-1)
        logvar_p = logvar_p.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

        # posterior q(z_t | h_{t-1}, r_t)
        post_stats = self.post_net(torch.cat([h_prev, r_t], dim=-1))
        mu_q, logvar_q = torch.chunk(post_stats, 2, dim=-1)
        logvar_q = logvar_q.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
        std_q = torch.exp(0.5 * logvar_q)

        # KL analytic
        kl = diag_normal_kl(mu_q, logvar_q, mu_p, logvar_p)   # (B,z_dim)
        kl = kl.flatten(1).sum(-1).mean()                     # scalar

        # MC estimate of E_q[NLL]
        nll_acc = torch.zeros((), device=h_prev.device, dtype=h_prev.dtype)

        # Expand h_t once for decode
        # h_rep = h_t.unsqueeze(1).expand(B, N_t, self.h_dim).reshape(B * N_t, self.h_dim)
        h_rep = h_t.repeat_interleave(N_t, dim=0)  # (B*N_t, h_dim)

        for _ in range(int(K)):
            z_t = mu_q + std_q * torch.randn_like(std_q)  # (B,z_dim)
            # z_rep = z_t.unsqueeze(1).expand(B, N_t, self.z_dim).reshape(B * N_t, self.z_dim)
            z_rep = z_t.repeat_interleave(N_t, dim=0)  # (B*N_t, z_dim)

            dec_stats = self.dec(torch.cat([h_rep, z_rep, x_flat], dim=-1))   # (B*N_t, 2*D_y)
            mu_y, logvar_y = torch.chunk(dec_stats, 2, dim=-1)                # (B*N_t, D_y)
            
            logvar_y = logvar_y.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
            var_y = torch.exp(logvar_y)
            logvar_eff = torch.log(var_y)

            nll_terms = 0.5 * (
                math.log(2 * math.pi)
                + logvar_eff
                + (y_flat - mu_y).pow(2) / var_y
            )  # (B*N_t, D_y)

            # sum over y-dim and points, mean over batch
            nll_k = nll_terms.sum(dim=-1).view(B, N_t).sum(dim=-1).mean()
            nll_acc = nll_acc + nll_k

        nll = nll_acc / float(K)
        loss = nll + float(beta) * kl

        stats: Dict[str, float] = {
            "nll": float(nll.item()),
            "kl": float(kl.item()),
            "loss": float(loss.item()),
        }
        return loss, stats, h_t

    
    @torch.no_grad()
    def predict(self, h_prev: torch.Tensor, x_t: torch.Tensor, K: int = 10):
        """
        Prior predictive samples:
        z_t ~ p(z_t | h_{t-1})
        y_{t,i} ~ p(y_{t,i} | h_{t-1}, z_t, x_{t,i})

        x_t can be (B,Dx) or (B,N_t,Dx).
        Returns:
        mu_y_samps:     (K, B*N_t, D_y)
        logvar_y_samps: (K, B*N_t, D_y)
        """
        x_bnd = _ensure_BND(x_t)
        B, N_t, D_x = x_bnd.shape
        x_flat = flatten_time_node(x_bnd)  # (B*N_t, D_x)

        # allow (1,B,H) or (B,H)
        if h_prev.dim() == 3:
            h_prev2 = h_prev.squeeze(0)
        else:
            h_prev2 = h_prev

        K = int(K)
        if K < 1:
            raise ValueError(f"K must be >= 1, got {K}")

        prior_stats = self.prior_net(h_prev2)
        mu_p, logvar_p = torch.chunk(prior_stats, 2, dim=-1)
        logvar_p = logvar_p.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
        std_p = torch.exp(0.5 * logvar_p)

        # Sample all z at once: (K,B,z) -> (K*B,z)
        eps = torch.stack([torch.randn_like(std_p) for _ in range(K)], dim=0)  # (K,B,z)
        z = mu_p.unsqueeze(0) + std_p.unsqueeze(0) * eps           # (K,B,z)
        z_kb = z.reshape(K * B, self.z_dim)                        # (K*B,z)

        # Expand h and x across K
        h_rep_base = h_prev2.repeat_interleave(N_t, dim=0)         # (B*N_t, h_dim)
        h_rep = h_rep_base.unsqueeze(0).expand(K, B * N_t, self.h_dim).reshape(K * B * N_t, self.h_dim)

        z_rep = z_kb.repeat_interleave(N_t, dim=0)                 # (K*B*N_t, z_dim)
        x_rep = x_flat.unsqueeze(0).expand(K, B * N_t, D_x).reshape(K * B * N_t, D_x)

        dec_stats = self.dec(torch.cat([h_rep, z_rep, x_rep], dim=-1))
        mu_y, logvar_y = torch.chunk(dec_stats, 2, dim=-1)         # (K*B*N_t, D_y)
        logvar_y = logvar_y.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

        mu_y = mu_y.view(K, B * N_t, self.y_dim)
        logvar_y = logvar_y.view(K, B * N_t, self.y_dim)
        return mu_y, logvar_y

    @torch.no_grad()
    def update_state(self, h_prev: torch.Tensor, x_t: torch.Tensor, y_t: torch.Tensor, K: Optional[int] = 1, double: Optional[bool] = True) -> torch.Tensor:
        """
        Deterministic filtering update for h using pooled embeddings r_t = mean_i phi_e([x_{t,i},y_{t,i}]).
        (K, double is ignored; kept only for interface symmetry.)
        """
        x_bnd = _ensure_BND(x_t)
        y_bnd = _ensure_BND(y_t)
        B, N_t, D_x = x_bnd.shape
        _, _, D_y = y_bnd.shape

        # x_flat = x_bnd.reshape(B * N_t, D_x)
        # y_flat = y_bnd.reshape(B * N_t, D_y)
        x_flat = flatten_time_node(x_bnd)
        y_flat = flatten_time_node(y_bnd)

        r_flat = self.phi_e(torch.cat([x_flat, y_flat], dim=-1))  # (B*N_t, e_dim)
        r_bne = r_flat.reshape(B, N_t, self.e_dim)
        r_t = _pool_mean_BD(r_bne)  # (B, e_dim)

        return self.gru(r_t, h_prev)


    @torch.no_grad()
    def _predict_reference(self, h_prev: torch.Tensor, x_t: torch.Tensor, K: int = 10):
        """
        Prior predictive samples:
          z_t ~ p(z_t | h_{t-1})
          y_{t,i} ~ p(y_{t,i} | h_{t-1}, z_t, x_{t,i})

        x_t can be (B,Dx) or (B,N_t,Dx).
        Returns:
          mu_y_samps:     (K, B*N_t, D_y)
          logvar_y_samps: (K, B*N_t, D_y)
        """
        x_bnd = _ensure_BND(x_t)
        B, N_t, D_x = x_bnd.shape
        # x_flat = x_bnd.reshape(B * N_t, D_x)
        x_flat = flatten_time_node(x_bnd)

        prior_stats = self.prior_net(h_prev)
        mu_p, logvar_p = torch.chunk(prior_stats, 2, dim=-1)
        logvar_p = logvar_p.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
        std_p = torch.exp(0.5 * logvar_p)

        # h_rep = h_prev.unsqueeze(1).expand(B, N_t, self.h_dim).reshape(B * N_t, self.h_dim)
        h_rep = h_prev.repeat_interleave(N_t, dim=0)  # (B*N_t, h_dim)

        mu_y_arr, logvar_y_arr = [], []
        for _ in range(int(K)):
            z_t = mu_p + std_p * torch.randn_like(std_p)  # (B,z_dim)
            # z_rep = z_t.unsqueeze(1).expand(B, N_t, self.z_dim).reshape(B * N_t, self.z_dim)
            z_rep = z_t.repeat_interleave(N_t, dim=0)     # (B*N_t, z_dim)

            dec_stats = self.dec(torch.cat([h_rep, z_rep, x_flat], dim=-1))
            mu_y, logvar_y = torch.chunk(dec_stats, 2, dim=-1)  # (B*N_t, D_y)

            logvar_y = logvar_y.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
            # logvar_y = logvar_y.clamp(min=math.log(1e-12), max=20.0)

            mu_y_arr.append(mu_y)
            logvar_y_arr.append(logvar_y)

        return torch.stack(mu_y_arr, dim=0), torch.stack(logvar_y_arr, dim=0)