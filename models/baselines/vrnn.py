
"""
Minimal VRNN (Chung et al., 2015) variant for 1D regression/classification streams.
We implement one-step ELBO with:
    prior:   p(z_t | h_{t-1})
    post:    q(z_t | x_t, y_t, h_{t-1})
    dec:     p(y_t | z_t, h_{t-1}, x_t)
    rec:     h_t = GRU(phi_x(x_t) + phi_z(z_t), h_{t-1})
"""
from typing import Tuple, Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def diag_normal_kl(mu_q, logvar_q, mu_p, logvar_p):
    return 0.5 * (logvar_p - logvar_q + (torch.exp(logvar_q) + (mu_q - mu_p).pow(2)) / torch.exp(logvar_p) - 1.0)


class VRNN(nn.Module):
    def __init__(self, x_dim: int, y_dim: int, h_dim: int = 128, z_dim: int = 16):
        super().__init__()
        self.x_dim, self.y_dim, self.h_dim, self.z_dim = x_dim, y_dim, h_dim, z_dim

        self.phi_x = nn.Sequential(nn.Linear(x_dim, 64), nn.ReLU())
        self.phi_z = nn.Sequential(nn.Linear(z_dim, 64), nn.ReLU())
        self.gru = nn.GRUCell(64 + 64, h_dim)

        self.prior = nn.Sequential(nn.Linear(h_dim, 128), nn.ReLU(), nn.Linear(128, 2 * z_dim))
        self.enc = nn.Sequential(nn.Linear(h_dim + x_dim + y_dim, 128), nn.ReLU(), nn.Linear(128, 2 * z_dim))
        self.dec = nn.Sequential(nn.Linear(h_dim + z_dim + x_dim, 128), nn.ReLU(), nn.Linear(128, 2 * y_dim))

    def init_state(self, batch_size: int, device=None):
        device = device or next(self.parameters()).device
        return torch.zeros(batch_size, self.h_dim, device=device)

    def elbo_step(self, h_prev: torch.Tensor, x_t: torch.Tensor, y_t: torch.Tensor, beta: float = 1.0):
        # Prior
        p_stats = self.prior(h_prev)
        mu_p, logvar_p = torch.chunk(p_stats, 2, dim=-1)

        # Posterior
        enc_stats = self.enc(torch.cat([h_prev, x_t, y_t], dim=-1))
        mu_q, logvar_q = torch.chunk(enc_stats, 2, dim=-1)
        std_q = torch.exp(0.5 * logvar_q)
        z_t = mu_q + std_q * torch.randn_like(std_q)

        # Recurrence
        h_t = self.gru(torch.cat([self.phi_x(x_t), self.phi_z(z_t)], dim=-1), h_prev)

        # Decode
        dec_stats = self.dec(torch.cat([h_t, z_t, x_t], dim=-1))
        mu_y, logvar_y = torch.chunk(dec_stats, 2, dim=-1)

        nll = 0.5 * (math.log(2 * math.pi) + logvar_y + (y_t - mu_y).pow(2) / torch.exp(logvar_y))
        nll = nll.flatten(1).sum(-1).mean()

        kl = diag_normal_kl(mu_q, logvar_q, mu_p, logvar_p).flatten(1).sum(-1).mean()

        elbo = -(nll + beta * kl)
        stats = {"nll": float(nll.item()), "kl": float(kl.item()), "elbo": float(elbo.item())}
        return elbo, stats, h_t

    @torch.no_grad()
    def predict(self, h_prev: torch.Tensor, x_t: torch.Tensor, K: int = 10):
        # Predictive via prior samples
        p_stats = self.prior(h_prev)
        mu_p, logvar_p = torch.chunk(p_stats, 2, dim=-1)
        std_p = torch.exp(0.5 * logvar_p)
        ys = []
        for _ in range(K):
            z_t = mu_p + std_p * torch.randn_like(std_p)
            h_t = self.gru(torch.cat([self.phi_x(x_t), self.phi_z(z_t)], dim=-1), h_prev)
            dec_stats = self.dec(torch.cat([h_t, z_t, x_t], dim=-1))
            mu_y, _ = torch.chunk(dec_stats, 2, dim=-1)
            ys.append(mu_y)
        ys = torch.stack(ys, dim=0)
        return ys.mean(0), ys.var(0, unbiased=False)
