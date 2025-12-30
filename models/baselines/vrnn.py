# models\baselines\vrnn.py

"""
Minimal VRNN (Chung et al., 2015) variant for 1D regression/classification streams.
We implement one-step ELBO with:
    prior:   p(z_t | h_{t-1})
    post:    q(z_t | x_t, y_t, h_{t-1})
    dec:     p(y_t | z_t, h_{t-1}, x_t)
    rec:     h_t = GRU(phi_x(x_t) + phi_z(z_t), h_{t-1})
"""
from typing import Tuple, Dict, Optional
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.general import flatten_time_node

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

def diag_normal_kl(mu_q, logvar_q, mu_p, logvar_p, eps: float = 1e-12):
    var_q = torch.exp(logvar_q).clamp_min(eps)
    var_p = torch.exp(logvar_p).clamp_min(eps)
    return 0.5 * (torch.log(var_p) - torch.log(var_q) + (var_q + (mu_q - mu_p).pow(2)) / var_p - 1.0)


class VRNN(nn.Module):
    def __init__(self, x_dim: int, y_dim: int, h_dim: int = 128, z_dim: int = 16, latent_dim: int = 64, hidden_dim: int = 128):
        super().__init__()
        self.x_dim, self.y_dim, self.h_dim, self.z_dim, self.latent_dim, self.hidden_dim = x_dim, y_dim, h_dim, z_dim, latent_dim, hidden_dim

        self.phi_x = nn.Sequential(nn.Linear(x_dim, latent_dim), nn.ReLU())
        self.phi_z = nn.Sequential(nn.Linear(z_dim, latent_dim), nn.ReLU())
        self.gru = nn.GRUCell(2*latent_dim, h_dim)

        # prior p(z_t | h_{t-1})
        self.prior = nn.Sequential(nn.Linear(h_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 2 * z_dim))

        # posterior q(z_t | x_t, y_t, h_{t-1})
        self.enc = nn.Sequential(nn.Linear(h_dim + x_dim + y_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 2 * z_dim))

        # decoder p(y_t | x_t, z_t, h_t)
        self.dec = nn.Sequential(nn.Linear(h_dim + z_dim + x_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, 2 * y_dim))

    def init_state(self, batch_size: int, device=None, double: bool = True):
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
        N_t-aware one-step ELBO.

        If x_t,y_t are (B,N_t,D), we:
          - pool for posterior & recurrence: x_bar = mean_i x_{t,i}, y_bar = mean_i y_{t,i}
          - score reconstruction per-point: sum_i log p(y_{t,i} | x_{t,i}, z_t, h_t)
        """
        x_bnd = _ensure_BND(x_t)
        y_bnd = _ensure_BND(y_t)
        B, N_t, D_x = x_bnd.shape
        _, _, D_y = y_bnd.shape
        # assert x_bnd.shape[0] == y_bnd.shape[0] and x_bnd.shape[1] == y_bnd.shape[1]

        # pooled evidence for posterior + GRU update (keeps Nt=1 exactly the same)
        x_bar = _pool_mean_BD(x_bnd)  # (B,D_x)
        y_bar = _pool_mean_BD(y_bnd)  # (B,D_y)

        # Prior p(z_t | h_{t-1})
        p_stats = self.prior(h_prev)
        mu_p, logvar_p = torch.chunk(p_stats, 2, dim=-1)

        # Posterior q(z_t | x_bar, y_bar, h_{t-1})
        enc_stats = self.enc(torch.cat([h_prev, x_bar, y_bar], dim=-1))
        mu_q, logvar_q = torch.chunk(enc_stats, 2, dim=-1)
        std_q = torch.exp(0.5 * logvar_q)

        # KL(q || p): analytic
        kl = diag_normal_kl(mu_q, logvar_q, mu_p, logvar_p)   # (B,z_dim)
        kl = kl.flatten(1).sum(-1).mean()                     # scalar

        # Flatten per-point x/y for reconstruction term
        # x_flat = x_bnd.reshape(B * N_t, D_x)                  # (B*N_t,D_x)
        # y_flat = y_bnd.reshape(B * N_t, D_y)                  # (B*N_t,D_y)
        x_flat = flatten_time_node(x_bnd)                       # (B*N_t,D_x)
        y_flat = flatten_time_node(y_bnd)                       # (B*N_t,D_y)

        nll_acc = torch.zeros((), device=h_prev.device, dtype=h_prev.dtype)
        h_acc = torch.zeros_like(h_prev)

        for _ in range(int(K)):
            eps = torch.randn_like(std_q)
            z_t = mu_q + std_q * eps                          # (B,z_dim)

            # recurrence uses pooled x_bar (so set -> belief)
            gru_in = torch.cat([self.phi_x(x_bar), self.phi_z(z_t)], dim=-1)
            h_t_k = self.gru(gru_in, h_prev)                  # (B,h_dim)

            # decode per point: expand h_t_k and z_t to match (B*N_t, ·)
            # h_rep = h_t_k.unsqueeze(1).expand(B, N_t, self.h_dim).reshape(B * N_t, self.h_dim)
            # z_rep = z_t.unsqueeze(1).expand(B, N_t, self.z_dim).reshape(B * N_t, self.z_dim)
            h_rep = h_t_k.repeat_interleave(N_t, dim=0)  # (B*N_t, h_dim)
            z_rep = z_t.repeat_interleave(N_t, dim=0)    # (B*N_t, z_dim)

            dec_stats = self.dec(torch.cat([h_rep, z_rep, x_flat], dim=-1))     # (B*N_t, 2*D_y)
            mu_y, logvar_y = torch.chunk(dec_stats, 2, dim=-1)                  # (B*N_t,D_y)

            var_y = torch.exp(logvar_y).clamp_min(1e-12)
            logvar_y_eff = torch.log(var_y)
            nll_terms = 0.5 * (
                math.log(2 * math.pi)
                + logvar_y_eff
                + (y_flat - mu_y).pow(2) / var_y)                               # (B*N_t,D_y)

            # scalar: sum over y-dim and points, average over batch
            nll_k = nll_terms.sum(dim=-1).view(B, N_t).sum(dim=-1).mean()       # scalar

            nll_acc = nll_acc + nll_k
            h_acc = h_acc + h_t_k

        nll = nll_acc / float(K)
        h_t = h_acc / float(K)

        loss = nll + beta * kl
        stats = {"nll": float(nll.item()), "kl": float(kl.item()), "loss": float(loss.item())}
        return loss, stats, h_t

    @torch.no_grad()
    def predict(self, h_prev: torch.Tensor, x_t: torch.Tensor, K: int = 10):
        """
        Prior predictive samples.

        x_t can be (B,Dx) or (B,N_t,Dx).
        Returns:
          mu_y_samps: (K, B*N_t, D_y)  (same as your other baselines expect)
          logvar_y_samps: (K, B*N_t, D_y)
        """
        x_bnd = _ensure_BND(x_t)
        B, N_t, D_x = x_bnd.shape
        x_bar = _pool_mean_BD(x_bnd)                          # (B,D_x)
        # x_flat = x_bnd.reshape(B * N_t, D_x)                  # (B*N_t,D_x)
        x_flat = flatten_time_node(x_bnd)

        p_stats = self.prior(h_prev)
        mu_p, logvar_p = torch.chunk(p_stats, 2, dim=-1)
        std_p = torch.exp(0.5 * logvar_p)

        mu_y_arr, logvar_y_arr = [], []
        for _ in range(int(K)):
            z_t = mu_p + std_p * torch.randn_like(std_p)      # (B,z_dim)
            h_t = self.gru(torch.cat([self.phi_x(x_bar), self.phi_z(z_t)], dim=-1), h_prev)

            # h_rep = h_t.unsqueeze(1).expand(B, N_t, self.h_dim).reshape(B * N_t, self.h_dim)
            # z_rep = z_t.unsqueeze(1).expand(B, N_t, self.z_dim).reshape(B * N_t, self.z_dim)
            h_rep = h_t.repeat_interleave(N_t, dim=0)  # (B*N_t, h_dim)
            z_rep = z_t.repeat_interleave(N_t, dim=0)    # (B*N_t, z_dim)


            dec_stats = self.dec(torch.cat([h_rep, z_rep, x_flat], dim=-1))
            mu_y, logvar_y = torch.chunk(dec_stats, 2, dim=-1)  # (B*N_t,D_y)
            logvar_y = logvar_y.clamp(min=math.log(1e-12), max=20.0)

            mu_y_arr.append(mu_y)
            logvar_y_arr.append(logvar_y)

        return torch.stack(mu_y_arr, dim=0), torch.stack(logvar_y_arr, dim=0)

    @torch.no_grad()
    def update_state(self, h_prev: torch.Tensor, x_t: torch.Tensor, y_t: torch.Tensor, K: int = 1, double: Optional[bool] = True) -> torch.Tensor:
        """
        Filtering update (posterior -> update h). Uses pooled (x_bar,y_bar).
        """
        dtype = torch.float64 if double else torch.float32
        x_bnd = _ensure_BND(x_t)
        y_bnd = _ensure_BND(y_t)
        x_bar = _pool_mean_BD(x_bnd)
        y_bar = _pool_mean_BD(y_bnd)

        enc_stats = self.enc(torch.cat([h_prev, x_bar, y_bar], dim=-1))
        mu_q, logvar_q = torch.chunk(enc_stats, 2, dim=-1)
        std_q = torch.exp(0.5 * logvar_q)

        h_acc = torch.zeros_like(h_prev, dtype=dtype)

        for _ in range(int(K)):
            z_t = mu_q + std_q * torch.randn_like(std_q)
            gru_in = torch.cat([self.phi_x(x_bar), self.phi_z(z_t)], dim=-1)
            h_acc = h_acc + self.gru(gru_in, h_prev)

        return h_acc / float(K)