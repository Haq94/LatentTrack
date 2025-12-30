# utils/metrics.py

import math
import torch
from typing import Tuple

from utils.general import _as_Nt_Dy

def moment_match(mu_samps: torch.Tensor, var_samps: torch.Tensor):
    mean = mu_samps.mean(dim=0)                       # (B,D)
    var_ale = var_samps.mean(dim=0)                   # (B,D)
    var_epi = mu_samps.var(dim=0, unbiased=False)     # (B,D)
    var_total = var_ale + var_epi
    return mean, var_total, var_ale, var_epi

def gaussian_log_prob(y: torch.Tensor, mu: torch.Tensor, var: torch.Tensor):
    # y, mu, var are (B,D)
    return -0.5 * (math.log(2 * math.pi) + torch.log(var) + (y - mu).pow(2) / var).sum(dim=-1)  # (B,)

def mixture_nll_per_point(
    y: torch.Tensor,
    mu_samps: torch.Tensor,
    var_samps: torch.Tensor,
    eps: float = 1e-12,
) -> torch.Tensor:
    """
    Per-point mixture NLL (each point has its own mixture).

    mu_samps : (K, N_t, D_y)
    var_samps: (K, N_t, D_y)
    y        : (N_t, D_y) or (1, N_t, D_y)

    Returns:
      nll_points: (N_t,)
        nll_points[i] = -log( (1/K) * sum_k N(y_i | mu_{k,i}, var_{k,i}) )
    """
    if mu_samps.ndim != 3 or var_samps.ndim != 3:
        raise ValueError(f"mu_samps/var_samps must be (K,N_t,Dy); got {mu_samps.shape}, {var_samps.shape}")
    if mu_samps.shape != var_samps.shape:
        raise ValueError(f"mu_samps {mu_samps.shape} != var_samps {var_samps.shape}")

    # y = _as_Nt_Dy(y)
    K, N_t, D_y = mu_samps.shape
    if y.shape != (N_t, D_y):
        raise ValueError(f"y {y.shape} incompatible with (K,N_t,Dy)=({K},{N_t},{D_y})")

    var = var_samps.clamp_min(eps)
    yK = y.unsqueeze(0)  # (1,N_t,Dy) -> broadcast to (K,N_t,Dy)

    logp = -0.5 * (
        math.log(2 * math.pi)
        + torch.log(var)
        + (yK - mu_samps).pow(2) / var
    ).sum(dim=-1)  # (K, N_t)

    logp_mix = torch.logsumexp(logp, dim=0) - math.log(K)  # (N_t,)
    return -logp_mix

def mixture_nll_joint_set(
    y: torch.Tensor,
    mu_samps: torch.Tensor,
    var_samps: torch.Tensor,
    eps: float = 1e-12,
    reduce: str = "sum",  # "sum" returns scalar set NLL; "mean" returns scalar / N_t
) -> torch.Tensor:
    """
    Joint-set mixture NLL (one component/sample k explains the entire set jointly).

    p(Y_set) = (1/K) * sum_k prod_i N(y_i | mu_{k,i}, var_{k,i})

    mu_samps : (K, N_t, D_y)
    var_samps: (K, N_t, D_y)
    y        : (N_t, D_y) or (1, N_t, D_y)

    Returns:
      scalar NLL for the whole set (optionally normalized by N_t if reduce="mean").
    """
    if mu_samps.ndim != 3 or var_samps.ndim != 3:
        raise ValueError(f"mu_samps/var_samps must be (K,N_t,Dy); got {mu_samps.shape}, {var_samps.shape}")
    if mu_samps.shape != var_samps.shape:
        raise ValueError(f"mu_samps {mu_samps.shape} != var_samps {var_samps.shape}")

    # y = _as_Nt_Dy(y)
    K, N_t, D_y = mu_samps.shape
    # if y.shape != (N_t, D_y):
    #     raise ValueError(f"y {y.shape} incompatible with (K,N_t,Dy)=({K},{N_t},{D_y})")

    var = var_samps.clamp_min(eps)
    yK = y.unsqueeze(0)  # (1,N_t,Dy) -> broadcast to (K,N_t,Dy)

    logp = -0.5 * (
        math.log(2 * math.pi)
        + torch.log(var)
        + (yK - mu_samps).pow(2) / var
    ).sum(dim=-1)  # (K, N_t)

    logp_set = logp.sum(dim=1)  # (K,)  product over points -> sum in log space
    logp_mix_set = torch.logsumexp(logp_set, dim=0) - math.log(K)  # scalar log p(Y_set)

    nll = -logp_mix_set
    if reduce == "sum":
        return nll
    elif reduce == "mean":
        return nll / max(N_t, 1)
    else:
        raise ValueError(f"reduce must be 'sum' or 'mean', got {reduce}")
    

def mixture_nll_batched(
    y: torch.Tensor,
    mu_samps: torch.Tensor,
    var_samps: torch.Tensor,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Batched mixture NLLs.

    Args:
        y        : (B, N_t, D_y)
        mu_samps : (K, B, N_t, D_y)
        var_samps: (K, B, N_t, D_y)

    Returns:
        nll_per_point : (B, N_t)   # per-point mixture NLL
        nll_set       : (B,)       # joint-set mixture NLL (reduce="sum" semantics)
    """
    # if y.ndim != 3:
    #     raise ValueError(f"y must be (B,N_t,D_y), got {tuple(y.shape)}")
    # if mu_samps.ndim != 4 or var_samps.ndim != 4:
    #     raise ValueError(
    #         f"mu_samps/var_samps must be (K,B,N_t,D_y), got {tuple(mu_samps.shape)}, {tuple(var_samps.shape)}"
    #     )
    # if mu_samps.shape != var_samps.shape:
    #     raise ValueError(f"mu_samps {tuple(mu_samps.shape)} != var_samps {tuple(var_samps.shape)}")

    K, B, N_t, D_y = mu_samps.shape
    # if y.shape != (B, N_t, D_y):
    #     raise ValueError(f"y {tuple(y.shape)} incompatible with (B,N_t,D_y)=({B},{N_t},{D_y})")

    logK = math.log(float(K))
    var = var_samps.clamp_min(eps)
    yK = y.unsqueeze(0)  # (1,B,N_t,Dy)

    logp = -0.5 * (
        math.log(2.0 * math.pi)
        + torch.log(var)
        + (yK - mu_samps).pow(2) / var
    ).sum(dim=-1)  # (K,B,N_t)

    # per-point mixture NLL (B,N_t)
    logp_mix_pt = torch.logsumexp(logp, dim=0) - logK
    nll_per_point = -logp_mix_pt

    # joint-set mixture NLL (B,)
    logp_set = logp.sum(dim=2)  # (K,B)
    logp_mix_set = torch.logsumexp(logp_set, dim=0) - logK
    nll_set = -logp_mix_set

    return nll_per_point, nll_set

    
