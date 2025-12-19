# models\baselines\vrnn.py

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

    def init_state(self, batch_size: int, device=None):
        device = device or next(self.parameters()).device
        return torch.zeros(batch_size, self.h_dim, device=device)

    def elbo_step(
        self,
        h_prev: torch.Tensor,
        x_t: torch.Tensor,
        y_t: torch.Tensor,
        beta: float = 1.0,
        K: int = 1,
    ):
        """
        One-step VRNN ELBO:

            ELBO_t = E_{q(z_t)}[ log p(y_t | x_t, z_t, h_t) ] - beta * KL(q || p),

        where q and p are diagonal Gaussians. `K` controls the number of Monte
        Carlo samples used to approximate the expectation over q.
        h_t is taken as the average of h_t^(k) over K samples.
        """
        # Prior p(z_t | h_{t-1})
        p_stats = self.prior(h_prev)
        mu_p, logvar_p = torch.chunk(p_stats, 2, dim=-1)

        # Posterior q(z_t | x_t, y_t, h_{t-1})
        enc_stats = self.enc(torch.cat([h_prev, x_t, y_t], dim=-1))
        mu_q, logvar_q = torch.chunk(enc_stats, 2, dim=-1)
        std_q = torch.exp(0.5 * logvar_q)

        # KL(q || p): analytic
        kl = diag_normal_kl(mu_q, logvar_q, mu_p, logvar_p)  # [B, z_dim]
        kl = kl.flatten(1).sum(-1).mean()                    # scalar

        # Monte Carlo over q for the reconstruction term
        nll_acc = 0.0
        h_acc = 0.0

        for _ in range(K):
            # sample z_t ~ q
            eps = torch.randn_like(std_q)
            z_t = mu_q + std_q * eps                         # [B, z_dim]

            # recurrence: h_t depends on z_t in VRNN
            gru_in = torch.cat([self.phi_x(x_t), self.phi_z(z_t)], dim=-1)
            h_t_k = self.gru(gru_in, h_prev)                 # [B, h_dim]

            # decode p(y_t | x_t, z_t, h_t)
            dec_stats = self.dec(torch.cat([h_t_k, z_t, x_t], dim=-1))
            mu_y, logvar_y = torch.chunk(dec_stats, 2, dim=-1)  # [B, y_dim]

            nll_terms = 0.5 * (
                math.log(2 * math.pi)
                + logvar_y
                + (y_t - mu_y).pow(2) / torch.exp(logvar_y)
            )                                                # [B, y_dim]
            nll_k = nll_terms.flatten(1).sum(-1).mean()      # scalar

            nll_acc = nll_acc + nll_k
            h_acc = h_acc + h_t_k

        # averages over MC
        nll = nll_acc / float(K)          # scalar
        h_t = h_acc / float(K)            # [B, h_dim]

        elbo = -(nll + beta * kl)
        stats = {
            "nll": float(nll.item()),
            "kl": float(kl.item()),
            "elbo": float(elbo.item()),
        }
        return elbo, stats, h_t


    @torch.no_grad()
    def predict(self, h_prev: torch.Tensor, x_t: torch.Tensor, K: int = 10):
        # Predictive via prior samples
        p_stats = self.prior(h_prev)
        mu_p, logvar_p = torch.chunk(p_stats, 2, dim=-1)
        std_p = torch.exp(0.5 * logvar_p)
        mu_y_arr, logvar_y_arr = [], []
        for _ in range(K):
            z_t = mu_p + std_p * torch.randn_like(std_p)
            h_t = self.gru(torch.cat([self.phi_x(x_t), self.phi_z(z_t)], dim=-1), h_prev)
            dec_stats = self.dec(torch.cat([h_t, z_t, x_t], dim=-1))
            mu_y, logvar_y = torch.chunk(dec_stats, 2, dim=-1)
            mu_y_arr.append(mu_y)
            logvar_y_arr.append(logvar_y)
        mu_y_arr = torch.stack(mu_y_arr, dim=0)
        logvar_y_arr = torch.stack(logvar_y_arr, dim=0)
        return mu_y_arr, logvar_y_arr
        # return ys.mean(0), ys.var(0, unbiased=False)

    @torch.no_grad()
    def update_state(
        self,
        h_prev: torch.Tensor,
        x_t: torch.Tensor,
        y_t: torch.Tensor,
        K: int = 1,
    ) -> torch.Tensor:
        # filtering update: z_t inferred from (h_{t-1}, x_t, y_t)
        enc_stats = self.enc(torch.cat([h_prev, x_t, y_t], dim=-1))
        mu_q, logvar_q = torch.chunk(enc_stats, 2, dim=-1)
        std_q = torch.exp(0.5 * logvar_q)

        h_acc = 0.0
        for _ in range(K):
            z_t = mu_q + std_q * torch.randn_like(std_q)
            gru_in = torch.cat([self.phi_x(x_t), self.phi_z(z_t)], dim=-1)
            h_acc = h_acc + self.gru(gru_in, h_prev)

        return h_acc / float(K)
