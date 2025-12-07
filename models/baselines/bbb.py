
import math
from typing import Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _softplus(x):  # numerically stable softplus
    return F.softplus(x)

def gaussian_kl_std_normal(mu, sigma, eps: float = 1e-8):
    """
    KL[ N(mu, sigma^2) || N(0, I) ] summed over parameter dims.
    If mu/sigma are (B, D, ...) -> returns (B,).
    If they are (D, ...)       -> returns scalar.
    """
    var = sigma * sigma
    kl = 0.5 * (mu.pow(2) + var - (var + eps).log() - 1.0)  # same shape as mu/sigma

    if kl.dim() <= 1:
        # 0D or 1D (e.g., bias vector or single scalar) -> scalar
        return kl.sum()
    else:
        # Has a leading batch dim -> sum over remaining dims, keep batch
        return kl.flatten(1).sum(-1) # sum over dims, keep batch dim


class BayesLinear(nn.Module):
    """
    Bayes-by-Backprop linear layer with diagonal Gaussian posterior, standard normal prior.
    Returns (y, kl) where kl is the KL for this layer, reduced to batch dimension.
    """
    def __init__(self, in_f: int, out_f: int):
        super().__init__()
        self.mu_w = nn.Parameter(torch.empty(out_f, in_f).normal_(0, 0.02))
        self.rho_w = nn.Parameter(torch.full((out_f, in_f), -3.0))
        self.mu_b = nn.Parameter(torch.zeros(out_f))
        self.rho_b = nn.Parameter(torch.full((out_f,), -3.0))

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        sigma_w = _softplus(self.rho_w)
        sigma_b = _softplus(self.rho_b)

        eps_w = torch.randn_like(self.mu_w)
        eps_b = torch.randn_like(self.mu_b)

        w = self.mu_w + sigma_w * eps_w
        b = self.mu_b + sigma_b * eps_b

        y = x @ w.T + b  # (B, out_f)

        # KL in closed form:
        kl_w = gaussian_kl_std_normal(self.mu_w, sigma_w)
        kl_b = gaussian_kl_std_normal(self.mu_b, sigma_b)
        # Expand KL to batch
        batch = x.shape[0]
        kl = (kl_w.sum() + kl_b.sum()) * torch.ones(batch, device=x.device)
        return y, kl


class BBBMLP(nn.Module):
    """
    Simple 2-layer Bayesian MLP returning predictive Gaussian parameters and KL.
    Output head returns (mu, logvar).
    """
    def __init__(self, in_dim: int, hidden: int, out_dim: int):
        super().__init__()
        self.l1 = BayesLinear(in_dim, hidden)
        self.l2 = BayesLinear(hidden, 2 * out_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, kl1 = self.l1(x)
        h = F.relu(h)
        out, kl2 = self.l2(h)
        mu, logvar = torch.chunk(out, 2, dim=-1)
        kl = kl1 + kl2
        return mu, logvar, kl

    @torch.no_grad()
    def predict(self, x: torch.Tensor, K: int = 10):
        """
        Monte Carlo predictive mean/variance under weight posterior using K samples.
        Returns (mean, var) of shape like output.
        """
        mus = []
        for _ in range(K):
            mu, logvar, _ = self.forward(x)
            mus.append(mu)
        mus = torch.stack(mus, dim=0)
        mean = mus.mean(0)
        var = mus.var(0, unbiased=False)
        return mean, var


def elbo_bbb(model: "BBBMLP", x: torch.Tensor, y: torch.Tensor, beta: float = 1.0):
    mu, logvar, kl = model(x)
    # Gaussian NLL
    nll = 0.5 * (math.log(2 * math.pi) + logvar + (y - mu).pow(2) / torch.exp(logvar))
    nll = nll.flatten(1).sum(-1).mean()  # average over batch
    kl_term = kl.mean()
    elbo = -(nll + beta * kl_term)
    return elbo, {"nll": float(nll.item()), "kl": float(kl_term.item()), "elbo": float(elbo.item())}
