# utils/general.py

import torch
import numpy as np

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
    assert x.dim() in (2, 3), f"Expected 2D or 3D tensor, got {x.shape}"
    return x.unsqueeze(1) if x.dim() == 2 else x

