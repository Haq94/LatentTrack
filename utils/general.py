# utils/general.py

from __future__ import annotations
import torch
import numpy as np
import time
from typing import Tuple



def flatten_time_node(x: torch.Tensor) -> torch.Tensor:
    """
    Flatten (L, N_t, D) -> (L*N_t, D) in time-major order:
      flat_idx = t * N_t + i

    Returns:
      x_flat: (L*N_t, D)
    """
    if x.ndim != 3:
        raise ValueError(f"flatten_time_node expects x.ndim==3 (L,N_t,D), got {tuple(x.shape)}")
    L, N_t, D = x.shape
    return x.reshape(L * N_t, D)


def unflatten_time_node(z: torch.Tensor, L: int, N_t: int) -> torch.Tensor:
    """
    Unflatten (..., L*N_t, D) -> (..., L, N_t, D) using the same time-major order.

    Works for:
      (Bflat, D)
      (Samp, Bflat, D)
      (any leading dims..., Bflat, D)

    Raises if Bflat != L*N_t to prevent silent bugs.
    """
    if z.ndim < 2:
        raise ValueError(f"unflatten_time_node expects z.ndim>=2, got {tuple(z.shape)}")
    *lead, Bflat, D = z.shape
    expected = int(L) * int(N_t)
    if int(Bflat) != expected:
        raise RuntimeError(f"Bflat mismatch: got {int(Bflat)}, expected {expected} (=L*N_t). z.shape={tuple(z.shape)}")
    return z.reshape(*lead, int(L), int(N_t), int(D))


def _seed_all(seed: int) -> None:
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

def _as_Nt_Dy(y: torch.Tensor) -> torch.Tensor:
    """Coerce y to (N_t, D_y) from (N_t, D_y) or (1, N_t, D_y)."""
    if y.ndim == 3:
        if y.shape[0] != 1:
            raise ValueError(f"y is 3D but first dim must be 1: got {y.shape}")
        y = y.squeeze(0)
    elif y.ndim != 2:
        raise ValueError(f"y must be (N_t,Dy) or (1,N_t,Dy), got {y.shape}")
    return y

def _ensure_BND(x: torch.Tensor) -> torch.Tensor:
    # Accept (B,D) -> (B,1,D)
    # Accept (B,N,D) -> unchanged
    # assert x.dim() in (2, 3), f"Expected 2D or 3D tensor, got {x.shape}"
    return x.unsqueeze(1) if x.dim() == 2 else x

def _now_sync(device: str) -> float:
    # Accurate GPU timings require synchronize.
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    return time.perf_counter()


