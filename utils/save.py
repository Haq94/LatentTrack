# utils\save.py

import numpy as np
import torch
from typing import Any, Dict


def _to_numpy(x: Any) -> Any:
    if torch.is_tensor(x):
        return x.detach().cpu().numpy()
    return x


def save_eval_out_npz(path: str, out: Dict[str, Any], save_raw_samples: bool = True) -> None:
    """
    Save `out` (scalars) + `out["series"]` (time series tensors) into one .npz.

    - Uses flat keys: scalar keys stay as-is; series keys get "series__" prefix.
    - No pickling; safe + reviewer-friendly.
    """
    flat = {}

    # scalars / top-level fields
    for k, v in out.items():
        if k == "series":
            continue
        flat[k] = _to_numpy(v)

    # series
    series = out.get("series", {})
    if not isinstance(series, dict):
        raise ValueError("out['series'] must be a dict")

    for k, v in series.items():
        if (not save_raw_samples) and (k in ("mu_samps", "var_samps")):
            continue
        flat[f"series__{k}"] = _to_numpy(v)

    np.savez_compressed(path, **flat)
