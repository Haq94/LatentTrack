
"""
Deterministic + Stochastic State-Space Model (DSSM) baseline.
A simple RSSM-like model:
    h_t = GRU(h_{t-1}, phi(e_t))            (deterministic state)
    prior:   p(z_t | h_{t-1}) = N(mu_p, sigma_p)
    post:    q(z_t | h_{t-1}, e_t) = N(mu_q, sigma_q)
    decoder: p(y_t | h_t, z_t, x_t) = N(mu_y, diag(sigma_y^2))
We train with one-step ELBO per step.
"""
from typing import Tuple, Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def normal_kl(mu_q, logvar_q, mu_p, logvar_p):
    # KL(q||p) for diagonal Gaussians
    return 0.5 * (logvar_p - logvar_q + (torch.exp(logvar_q) + (mu_q - mu_p).pow(2)) / torch.exp(logvar_p) - 1.0)


class DSSM(nn.Module):
    def __init__(self, x_dim: int, y_dim: int, h_dim: int = 128, z_dim: int = 16):
        super().__init__()
        self.x_dim, self.y_dim, self.h_dim, self.z_dim = x_dim, y_dim, h_dim, z_dim

        self.phi_e = nn.Sequential(
            nn.Linear(x_dim + y_dim, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU()
        )
        self.gru = nn.GRUCell(128, h_dim)

        # prior p(z_t | h_{t-1})
        self.prior_net = nn.Sequential(
            nn.Linear(h_dim, 128), nn.ReLU(),
            nn.Linear(128, 2 * z_dim)
        )
        # posterior q(z_t | h_{t-1}, e_t)
        self.post_net = nn.Sequential(
            nn.Linear(h_dim + 128, 128), nn.ReLU(),
            nn.Linear(128, 2 * z_dim)
        )
        # decoder p(y_t | h_t, z_t, x_t)
        self.dec = nn.Sequential(
            nn.Linear(h_dim + z_dim + x_dim, 128), nn.ReLU(),
            nn.Linear(128, 2 * y_dim)
        )

    def init_state(self, batch_size: int, device=None):
        device = device or next(self.parameters()).device
        return torch.zeros(batch_size, self.h_dim, device=device)

    def elbo_step(self, h_prev: torch.Tensor, x_t: torch.Tensor, y_t: torch.Tensor, beta: float = 1.0):
        # Embed observation pair
        e_t = self.phi_e(torch.cat([x_t, y_t], dim=-1))
        # Prior from h_{t-1}
        prior_stats = self.prior_net(h_prev)
        mu_p, logvar_p = torch.chunk(prior_stats, 2, dim=-1)
        # Posterior uses h_{t-1} and e_t
        post_stats = self.post_net(torch.cat([h_prev, e_t], dim=-1))
        mu_q, logvar_q = torch.chunk(post_stats, 2, dim=-1)

        # Sample z_t from q
        std_q = torch.exp(0.5 * logvar_q)
        eps = torch.randn_like(std_q)
        z_t = mu_q + std_q * eps

        # Deterministic state update h_t
        h_t = self.gru(e_t, h_prev)

        # Decode y
        dec_stats = self.dec(torch.cat([h_t, z_t, x_t], dim=-1))
        mu_y, logvar_y = torch.chunk(dec_stats, 2, dim=-1)
        nll = 0.5 * (math.log(2 * math.pi) + logvar_y + (y_t - mu_y).pow(2) / torch.exp(logvar_y))
        nll = nll.flatten(1).sum(-1).mean()

        # KL(q||p)
        kl = normal_kl(mu_q, logvar_q, mu_p, logvar_p).flatten(1).sum(-1).mean()

        elbo = -(nll + beta * kl)
        stats = {"nll": float(nll.item()), "kl": float(kl.item()), "elbo": float(elbo.item())}
        return elbo, stats, h_t

    @torch.no_grad()
    def predict(self, h_prev: torch.Tensor, x_t: torch.Tensor, K: int = 10):
        # Predictive under prior
        prior_stats = self.prior_net(h_prev)
        mu_p, logvar_p = torch.chunk(prior_stats, 2, dim=-1)
        std_p = torch.exp(0.5 * logvar_p)
        ys = []
        for _ in range(K):
            z_t = mu_p + std_p * torch.randn_like(std_p)
            h_t = h_prev
            dec_stats = self.dec(torch.cat([h_t, z_t, x_t], dim=-1))
            mu_y, logvar_y = torch.chunk(dec_stats, 2, dim=-1)
            ys.append(mu_y)
        ys = torch.stack(ys, dim=0)
        return ys.mean(0), ys.var(0, unbiased=False)
