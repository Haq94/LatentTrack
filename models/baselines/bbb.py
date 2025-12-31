# models/baselines/bbb.py
from __future__ import annotations

import math
from typing import Tuple, Dict, Any, Optional, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.general import flatten_time_node, unflatten_time_node


# --------------------------- helpers ---------------------------

LOGVAR_CLAMP_MIN = -16
LOGVAR_CLAMP_MAX = 6

def _softplus(x: torch.Tensor) -> torch.Tensor:
    """Numerically stable softplus."""
    return F.softplus(x)


def gaussian_kl_std_normal_param(mu: torch.Tensor, sigma: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    KL[ N(mu, sigma^2) || N(0, I) ] for *parameter tensors* (no batch dim).
    Returns a scalar tensor ().

    This is the BBB case: mu/sigma are layer parameters like:
      - weights: [out_f, in_f]
      - bias:    [out_f]
    """
    # assert mu.shape == sigma.shape, f"mu/sigma must have same shape, got {mu.shape} vs {sigma.shape}"
    var = sigma * sigma
    kl = 0.5 * (mu.pow(2) + var - torch.log(var + eps) - 1.0)  # same shape as mu
    return kl.sum()  # scalar

# --------------------------- modules ---------------------------

class BayesLinear(nn.Module):
    """
    Bayes-by-Backprop linear layer with diagonal Gaussian posterior and standard normal prior.

    Posterior:
      w ~ N(mu_w, sigma_w^2),  b ~ N(mu_b, sigma_b^2)
    Prior:
      N(0, I)

    Returns:
      y  : [B, out_f]
      kl : [B]   (scalar KL replicated across the batch)
    """
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        assert in_f > 0 and out_f > 0
        self.in_f = int(in_f)
        self.out_f = int(out_f)

        self.mu_w = nn.Parameter(torch.empty(out_f, in_f).normal_(0.0, 0.02))
        self.rho_w = nn.Parameter(torch.full((out_f, in_f), -3.0))
        self.mu_b = nn.Parameter(torch.zeros(out_f))
        self.rho_b = nn.Parameter(torch.full((out_f,), -3.0))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # Enforce x shape [B, in_f]
        # x = _ensure_2d(x, self.in_f, name="BayesLinear.x")
        if x.ndim == 3:
            x = flatten_time_node(x)   # (B,N_t,D) -> (B*N_t,D)
        B = x.shape[0]

        sigma_w = _softplus(self.rho_w)  # [out_f, in_f]
        sigma_b = _softplus(self.rho_b)  # [out_f]

        # Reparameterized sample of weights
        w = self.mu_w + sigma_w * torch.randn_like(self.mu_w)
        b = self.mu_b + sigma_b * torch.randn_like(self.mu_b)

        # Linear
        y = x @ w.t() + b  # [B, out_f]
        # assert y.shape == (B, self.out_f)

        # # KL is a scalar for the layer parameters, then replicated to [B]
        # kl_w = gaussian_kl_std_normal_param(self.mu_w, sigma_w)  # scalar
        # kl_b = gaussian_kl_std_normal_param(self.mu_b, sigma_b)  # scalar
        # kl = kl_w + kl_b                                  # scalar

        # assert kl.dim() == 0
        return y
    
    def kl_divergence(self) -> torch.Tensor:
        sigma_w = _softplus(self.rho_w)
        sigma_b = _softplus(self.rho_b)
        kl_w = gaussian_kl_std_normal_param(self.mu_w, sigma_w)
        kl_b = gaussian_kl_std_normal_param(self.mu_b, sigma_b)
        return kl_w + kl_b  # scalar


class BBBMLP(nn.Module):
    """
    BBB MLP with Gaussian head (mu, logvar).

    forward(x) returns:
      mu     : [B, y_dim]
      logvar : [B, y_dim]
      kl     : [B]  (sum of layer KLs replicated across batch)
    """
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        # assert in_dim > 0 and hidden > 0 and out_dim > 0
        self.in_dim = int(in_dim)
        self.out_dim = int(out_dim)

        self.l1 = BayesLinear(in_dim, hidden)
        self.l2 = BayesLinear(hidden, hidden)
        self.l3 = BayesLinear(hidden, 2 * out_dim)

    def forward(
        self,
        x: torch.Tensor,
        K: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Returns:
        mu     : [K, B, D] if K>1 else [B, D]
        logvar : same
        kl     : scalar (averaged over MC)
        """
        # assert K >= 1
        B, N_t, Dx = x.shape
        mus, logvars = [], []
        for _ in range(K):
            mu, logvar = self._forward_single(x)
            mus.append(mu)
            logvars.append(logvar)
            # assert kl.dim() == 0, f"KL must be scalar, got {tuple(kl.shape)}"
            # kls.append(kl)         # scalar per MC draw

        mu = torch.stack(mus, dim=0)                # (K,B*N_t,D)
        logvar = torch.stack(logvars, dim=0)        # (K,B*N_t,D)
        # kl = torch.stack(kls).mean()                # scalar

        # if K == 1:
        #     return mu[0], logvar[0]

        # Unflatten
        mu = unflatten_time_node(mu, L=B, N_t=N_t)              # (K, B, N_t, D_y) 
        logvar = unflatten_time_node(logvar, L=B, N_t=N_t)      # (K, B, N_t, D_y) 

        return mu, logvar

    def _forward_single(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # Normalize input shape early
        # x = _ensure_2d(x, self.in_dim, name="BBBMLP.x")
        if x.ndim == 3:
            x = flatten_time_node(x)   # (B,N_t,D) -> (B*N_t,D)
        B = x.shape[0]

        h = self.l1(x)   # [B,H], [B]
        h = F.relu(h)

        h = self.l2(h)   # [B,H], [B]
        h = F.relu(h)

        out = self.l3(h) # [B,2D], [B]
        # assert out.shape == (B, 2 * self.out_dim)

        mu, logvar = torch.chunk(out, 2, dim=-1)  # each [B,D]
        logvar = logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
        # assert mu.shape == (B, self.out_dim)
        # assert logvar.shape == (B, self.out_dim)

        # kl = kl1 + kl2 + kl3
        # assert kl.dim() == 0
        return mu, logvar
    
    def kl_divergence(self) -> torch.Tensor:
        return self.l1.kl_divergence() + self.l2.kl_divergence() + self.l3.kl_divergence()

    @torch.no_grad()
    def predict(self, x: torch.Tensor, K: int = 10) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Draw K weight-posterior samples, returning a Gaussian mixture:
          mu_s     : [K, B, D]
          logvar_s : [K, B, D]

        (No moment matching here. Do that later in eval if desired.)
        """
        # assert K >= 1
        # x = _ensure_2d(x, self.in_dim, name="BBBMLP.predict.x")
        B, N_t, Dx = x.shape
        x = flatten_time_node(x)   # (B,N_t,D) -> (B*N_t,D)

        mus: List[torch.Tensor] = []
        logvars: List[torch.Tensor] = []
        for _ in range(K):
            mu, logvar = self._forward_single(x)
            logvar = logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
            mus.append(mu)
            logvars.append(logvar)

        mu_s = torch.stack(mus, dim=0)                              # (K, B*N_t, D_y) 
        logvar_s = torch.stack(logvars, dim=0)                      # (K, B*N_t, D_y) 

        # Unflatten
        mu_s = unflatten_time_node(mu_s, L=B, N_t=N_t)              # (K, B, N_t, D_y) 
        logvar_s = unflatten_time_node(logvar_s, L=B, N_t=N_t)      # (K, B, N_t, D_y) 

        # assert mu_s.ndim == 3 and logvar_s.ndim == 3
        # assert mu_s.shape == logvar_s.shape
        return mu_s, logvar_s
