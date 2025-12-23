# training\trainer.py
"""
Refactor of `training/train_baselines.py` and `training/train_latenttrack.py` into a
single, importable Trainer class.

Goal (for your workflow):
  - In main.py (or a notebook), you can do:
        from trainer import Trainer
        trainer = Trainer(args)
        trainer.train()

This file is intentionally a *thin structural refactor* of the existing scripts:
it preserves behavior and naming, so later we can safely add the (t, N_t, ·)
pooling/flattening adapters without rewriting everything again.
"""

from __future__ import annotations

import os
import numpy as np
import torch
import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# -------------------- Models / data (same imports as the scripts) --------------------

from data.synthetic_e1 import SyntheticE1

from models.baselines.bbb import BBBMLP
from models.baselines.deep_ensemble import DeepEnsemble
from models.baselines.dssm import DSSM
from models.baselines.mc_dropout import MCDropoutNet
from models.baselines.mlp import MLP
from models.baselines.ttt import TTTWrapper
from models.baselines.vrnn import VRNN

from models.latenttrack import LatentTrack
from models.backbones.gru_summarizer import GRUSummarizer, Enc
from models.predictor_template import predictor_template

from training.algorithms import LatentTrackTrainer, TrainerCfg

from utils.checkpoint import save_ensemble, save_lt_bundle, save_single
from utils.timing import wrap_trainer_for_timing
from utils.weights import WindowWeighter
from utils.save import _to_numpy, save_eval_out_npz

def _ensure_BND(x: torch.Tensor) -> torch.Tensor:
    # Accept (B,D) -> (B,1,D)
    # Accept (B,N,D) -> unchanged
    assert x.dim() in (2, 3), f"Expected 2D or 3D tensor, got {x.shape}"
    return x.unsqueeze(1) if x.dim() == 2 else x

def moment_match(mu_samps: torch.Tensor, var_samps: torch.Tensor):
    mean = mu_samps.mean(dim=0)                       # (B,D)
    var_ale = var_samps.mean(dim=0)                   # (B,D)
    var_epi = mu_samps.var(dim=0, unbiased=False)     # (B,D)
    var_total = var_ale + var_epi
    return mean, var_total, var_ale, var_epi

def gaussian_log_prob(y: torch.Tensor, mu: torch.Tensor, var: torch.Tensor):
    # y, mu, var are (B,D)
    return -0.5 * (math.log(2 * math.pi) + torch.log(var) + (y - mu).pow(2) / var).sum(dim=-1)  # (B,)

def _as_Nt_Dy(y: torch.Tensor) -> torch.Tensor:
    """Coerce y to (N_t, D_y) from (N_t, D_y) or (1, N_t, D_y)."""
    if y.ndim == 3:
        if y.shape[0] != 1:
            raise ValueError(f"y is 3D but first dim must be 1: got {y.shape}")
        y = y.squeeze(0)
    elif y.ndim != 2:
        raise ValueError(f"y must be (N_t,Dy) or (1,N_t,Dy), got {y.shape}")
    return y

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

    y = _as_Nt_Dy(y)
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

    y = _as_Nt_Dy(y)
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

    logp_set = logp.sum(dim=1)  # (K,)  product over points -> sum in log space
    logp_mix_set = torch.logsumexp(logp_set, dim=0) - math.log(K)  # scalar log p(Y_set)

    nll = -logp_mix_set
    if reduce == "sum":
        return nll
    elif reduce == "mean":
        return nll / max(N_t, 1)
    else:
        raise ValueError(f"reduce must be 'sum' or 'mean', got {reduce}")

def _seed_all(seed: int) -> None:
    seed = int(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


@dataclass
class TrainReturn:
    """Lightweight return object for scripts/tests."""
    model: Any
    optimizer: Optional[Any]
    logs: Dict[str, float]
    test_metrics: Dict[str, float]
    ckpt_path: Optional[Path] = None


class Trainer:
    """Unified trainer for streaming regression experiments.

    - Supports LatentTrack and all baselines.
    - Keeps the existing update logic (exact/chunk/approx for LT; window/stride for baselines).
    - Later we will inject the (N_t) pooling/flatten adapters here.
    """

    def __init__(self, args: argparse.Namespace):
        self.args = args

        # device default
        if getattr(self.args, "device", None) is None:
            self.args.device = "cuda" if torch.cuda.is_available() else "cpu"

        # seed default
        if getattr(self.args, "seed", None) is None:
            self.args.seed = 0

        # eval defaults (match config naming)
        if not hasattr(self.args, "T_eval"):
            self.args.T_eval = self.args.T
        if not hasattr(self.args, "seed_eval"):
            self.args.seed_eval = self.args.seed + 10_000
        if not hasattr(self.args, "K_eval"):
            self.args.K_eval = getattr(self.args, "K", 1)

        # Baseline naming bridge: config uses model_name, scripts often use args.model
        if getattr(self.args, "model", None) is None and getattr(self.args, "model_name", None) is not None:
            self.args.model = str(self.args.model_name)

        # Window/stride aliases for LT trainer
        if getattr(self.args, "W", None) is None and getattr(self.args, "window", None) is not None:
            self.args.W = int(self.args.window)
        if getattr(self.args, "S", None) is None and getattr(self.args, "stride", None) is not None:
            self.args.S = int(self.args.stride)

        # Make sure both (W,S) and (window,stride) exist if either exists.
        if getattr(self.args, "window", None) is None and getattr(self.args, "W", None) is not None:
            self.args.window = int(self.args.W)
        if getattr(self.args, "stride", None) is None and getattr(self.args, "S", None) is not None:
            self.args.stride = int(self.args.S)

        # LT naming bridges from gen_config (matches your train_latenttrack.py)
        if getattr(self.args, "K", None) is None and getattr(self.args, "lt_K", None) is not None:
            self.args.K = int(self.args.lt_K)

        if getattr(self.args, "structured", None) is None and getattr(self.args, "lt_structured", None) is not None:
            self.args.structured = bool(self.args.lt_structured)

        if getattr(self.args, "kl_mc", None) is None and getattr(self.args, "lt_kl_mc", None) is not None:
            self.args.kl_mc = int(self.args.lt_kl_mc)

        if getattr(self.args, "lt_hidden_dim", None) is None and getattr(self.args, "lt_hyper_hidden_dim", None) is not None:
            self.args.lt_hidden_dim = int(self.args.lt_hyper_hidden_dim)

    # -------------------- IO helpers (mirrors scripts) --------------------

    def _default_run_dir(self) -> Path:
        args = self.args
        stamp = time.strftime("%Y%m%d_%H%M%S")

        model_tag = str(getattr(args, "model", getattr(args, "model_name", "model")))

        parts = [
            model_tag,
            f"seed{getattr(args, 'seed', 0)}",
            f"T{getattr(args, 'T', 'na')}",
        ]

        if hasattr(args, "window"):
            parts.append(f"W{getattr(args, 'window')}")
        if hasattr(args, "stride"):
            parts.append(f"S{getattr(args, 'stride')}")

        # LT add-ons
        if model_tag.lower() in ["latenttrack", "lt"]:
            parts.insert(0, "latenttrack")
            parts.append(str(getattr(args, "algo", "algo")))
            parts.append("structured" if getattr(args, "structured", False) else "unstructured")

        run_name = getattr(args, "run_name", "")
        if run_name:
            parts.append(run_name)

        parts.append(stamp)

        root = Path("runs") / ("latenttrack" if model_tag.lower() in ["latenttrack", "lt"] else "baselines")
        return root / "_".join(parts)

    def _ckpt_path(self, run_dir: Path, tag: str) -> Path:
        args = self.args
        model_tag = str(getattr(args, "model", getattr(args, "model_name", "model")))
        if model_tag.lower() in ["latenttrack", "lt"]:
            return run_dir / f"latenttrack_{getattr(args, 'algo', 'algo')}_{tag}.pt"
        return run_dir / f"{model_tag}_{tag}.pt"

    # -------------------- Data helpers --------------------

    def materialize_stream(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Materialize a single stream as:
        x_seq: (T, N_t, x_dim)
        y_seq: (T, N_t, y_dim)

        This matches SyntheticE1 which yields (N_t, D) per time step.
        """
        args = self.args
        ds = SyntheticE1(T=args.T, seed=args.seed, N_t=getattr(args, "N_t", 1))
        loader = DataLoader(ds, batch_size=1, num_workers=0)

        xs: List[torch.Tensor] = []
        ys: List[torch.Tensor] = []

        for x, y, _t in loader:
            # x,y expected: (B=1, N_t, D)
            assert isinstance(x, torch.Tensor) and isinstance(y, torch.Tensor)
            assert x.dim() == 3 and y.dim() == 3, f"Expected (B,N_t,D). Got x={x.shape}, y={y.shape}"
            assert x.shape[0] == 1 and y.shape[0] == 1, f"Expected batch_size=1. Got x={x.shape}, y={y.shape}"
            assert x.shape[1] == y.shape[1], f"N_t mismatch: x={x.shape}, y={y.shape}"

            xs.append(x[0])  # -> (N_t, D)
            ys.append(y[0])  # -> (N_t, D)

        x_seq = torch.stack(xs, dim=0)  # (T, N_t, D)
        y_seq = torch.stack(ys, dim=0)  # (T, N_t, D)
        return x_seq, y_seq


    # -------------------- Eval helpers (mirrors scripts) --------------------

    @torch.no_grad()
    def eval_regression(self, model: nn.Module, save_folder: Path) -> Dict[str, Any]:
        """
        Returns a FLAT dict of numpy arrays + python scalars (int/float), ready for np.savez.

        Keys:
        Scalars:
            mse, rmse, nll_pt, nll_set, var_ale, var_epi, var_tot, cov1, cov2

        Series (prefixed with 'series__'):
            series__t           : (T,)
            series__x           : (T, N_t, D_x)
            series__y           : (T, N_t, D_y)
            series__mu_samps    : (T, K, N_t, D_y)
            series__var_samps   : (T, K, N_t, D_y)
            series__mean        : (T, N_t, D_y)
            series__var_ale     : (T, N_t, D_y)
            series__var_epi     : (T, N_t, D_y)
            series__var_tot     : (T, N_t, D_y)
            series__mse_pt      : (T, N_t)
            series__nll_pt      : (T, N_t)
            series__nll_set     : (T,)
            series__cov1        : (T,)
            series__cov2        : (T,)
        """
        args = self.args
        device = args.device
        K = int(getattr(model, "M", getattr(args, "K_eval", 1)))

        model.eval()
        ds = SyntheticE1(T=args.T_eval, seed=args.seed_eval, N_t=args.N_t)
        loader = DataLoader(ds, batch_size=1, num_workers=0)

        # --- storage per time step (store as torch CPU first, convert once at end) ---
        ts: List[int] = []
        x_T: List[torch.Tensor] = []            # (N_t, D_x)
        y_T: List[torch.Tensor] = []            # (N_t, D_y)

        mu_samps_T: List[torch.Tensor] = []     # (K, N_t, D_y)
        var_samps_T: List[torch.Tensor] = []    # (K, N_t, D_y)

        mean_T: List[torch.Tensor] = []         # (N_t, D_y)
        var_ale_T: List[torch.Tensor] = []      # (N_t, D_y)
        var_epi_T: List[torch.Tensor] = []      # (N_t, D_y)
        var_tot_T: List[torch.Tensor] = []      # (N_t, D_y)

        mse_pt_T: List[torch.Tensor] = []       # (N_t,)
        nll_pt_T: List[torch.Tensor] = []       # (N_t,)
        nll_set_T: List[torch.Tensor] = []      # scalar

        cov1_T: List[torch.Tensor] = []         # scalar
        cov2_T: List[torch.Tensor] = []         # scalar

        # --- scalar accumulators ---
        sum_mse = 0.0
        sum_rmse = 0.0
        sum_nll_pt_mean = 0.0
        sum_nll_set = 0.0
        sum_var_ale = 0.0
        sum_var_epi = 0.0
        sum_var_tot = 0.0
        sum_cov1 = 0.0
        sum_cov2 = 0.0
        n_steps = 0

        for x, y, t in loader:
            x = _ensure_BND(x.to(device))  # (1, N_t, D_x)
            y = _ensure_BND(y.to(device))  # (1, N_t, D_y)

            if x.ndim != 3 or y.ndim != 3:
                raise ValueError(f"Expected (B,N,D). Got x={x.shape}, y={y.shape}")
            B, N_t, D_y = y.shape
            if B != 1:
                raise ValueError(f"Online eval expects B=1; got B={B}")

            # ---- predict K samples ----
            mu_samps, logvar_samps = model.predict(x=x, K=K)

            # Contract: predict returns (K, N_t, D_y)
            if mu_samps.ndim != 3 or logvar_samps.ndim != 3:
                raise ValueError(
                    f"predict must return (K,N_t,D_y). Got mu {mu_samps.shape}, logvar {logvar_samps.shape}"
                )
            if mu_samps.shape != logvar_samps.shape:
                raise ValueError(f"mu/logvar mismatch: {mu_samps.shape} vs {logvar_samps.shape}")
            if mu_samps.shape[0] != K:
                raise ValueError(f"K mismatch: requested K={K}, got {mu_samps.shape[0]}")
            if mu_samps.shape[1] != N_t:
                raise ValueError(f"N_t mismatch: expected N_t={N_t}, got {mu_samps.shape[1]}")

            var_samps = torch.exp(logvar_samps).clamp_min(1e-12)

            x_nt = x[0]  # (N_t, D_x)
            y_nt = y[0]  # (N_t, D_y)

            # ---- moment matching (per point) ----
            mean, var_tot, var_ale, var_epi = moment_match(mu_samps, var_samps)  # (N_t,D_y)

            # ---- per-point MSE/RMSE ----
            mse_per_point = (mean - y_nt).pow(2).mean(dim=-1)                 # (N_t,)
            rmse_per_point = torch.sqrt(mse_per_point.clamp_min(0.0))         # (N_t,)

            # ---- NLLs ----
            nll_per_point = mixture_nll_per_point(y_nt, mu_samps, var_samps)  # (N_t,)
            nll_set = mixture_nll_joint_set(y_nt, mu_samps, var_samps, reduce="sum")  # scalar

            # ---- coverage (moment-matched Gaussian) ----
            sigma = torch.sqrt(var_tot.clamp_min(1e-12))  # (N_t, D_y)
            err = (y_nt - mean).abs()
            cov1 = (err <= 1.0 * sigma).float().mean()    # scalar
            cov2 = (err <= 2.0 * sigma).float().mean()    # scalar

            # ---- store (CPU tensors) ----
            ts.append(int(t.item()) if torch.is_tensor(t) else int(t))
            x_T.append(x_nt.detach().cpu())
            y_T.append(y_nt.detach().cpu())

            mu_samps_T.append(mu_samps.detach().cpu())
            var_samps_T.append(var_samps.detach().cpu())

            mean_T.append(mean.detach().cpu())
            var_ale_T.append(var_ale.detach().cpu())
            var_epi_T.append(var_epi.detach().cpu())
            var_tot_T.append(var_tot.detach().cpu())

            mse_pt_T.append(mse_per_point.detach().cpu())
            nll_pt_T.append(nll_per_point.detach().cpu())
            nll_set_T.append(nll_set.detach().cpu())

            cov1_T.append(cov1.detach().cpu())
            cov2_T.append(cov2.detach().cpu())

            # ---- aggregate scalars (mean over points, then mean over time) ----
            sum_mse += float(mse_per_point.mean().item())
            sum_rmse += float(rmse_per_point.mean().item())
            sum_nll_pt_mean += float(nll_per_point.mean().item())
            sum_nll_set += float(nll_set.item())

            sum_var_ale += float(var_ale.mean().item())
            sum_var_epi += float(var_epi.mean().item())
            sum_var_tot += float(var_tot.mean().item())

            sum_cov1 += float(cov1.item())
            sum_cov2 += float(cov2.item())

            n_steps += 1

        n_steps = max(1, n_steps)
        T = n_steps

        # ---- stack to tensors, then convert ONCE to numpy ----
        series_t = np.asarray(ts, dtype=np.int64)                                # (T,)
        series_x = torch.stack(x_T, dim=0).numpy()                               # (T,N_t,D_x)
        series_y = torch.stack(y_T, dim=0).numpy()                               # (T,N_t,D_y)

        series_mu_samps = torch.stack(mu_samps_T, dim=0).numpy()                 # (T,K,N_t,D_y)
        series_var_samps = torch.stack(var_samps_T, dim=0).numpy()               # (T,K,N_t,D_y)

        series_mean = torch.stack(mean_T, dim=0).numpy()                         # (T,N_t,D_y)
        series_var_ale = torch.stack(var_ale_T, dim=0).numpy()                   # (T,N_t,D_y)
        series_var_epi = torch.stack(var_epi_T, dim=0).numpy()                   # (T,N_t,D_y)
        series_var_tot = torch.stack(var_tot_T, dim=0).numpy()                   # (T,N_t,D_y)

        series_mse_pt = torch.stack(mse_pt_T, dim=0).numpy()                     # (T,N_t)
        series_nll_pt = torch.stack(nll_pt_T, dim=0).numpy()                     # (T,N_t)
        series_nll_set = torch.stack(nll_set_T, dim=0).view(-1).numpy()          # (T,)

        series_cov1 = torch.stack(cov1_T, dim=0).view(-1).numpy()                # (T,)
        series_cov2 = torch.stack(cov2_T, dim=0).view(-1).numpy()                # (T,)

        out: Dict[str, Any] = {
            # scalars
            "mse": float(sum_mse / n_steps),
            "rmse": float(sum_rmse / n_steps),
            "nll_pt": float(sum_nll_pt_mean / n_steps),
            "nll_set": float(sum_nll_set / n_steps),
            "var_ale": float(sum_var_ale / n_steps),
            "var_epi": float(sum_var_epi / n_steps),
            "var_tot": float(sum_var_tot / n_steps),
            "cov1": float(sum_cov1 / n_steps),
            "cov2": float(sum_cov2 / n_steps),

            # series (flat keys)
            "series__t": series_t,
            "series__x": series_x,
            "series__y": series_y,
            "series__mu_samps": series_mu_samps,
            "series__var_samps": series_var_samps,
            "series__mean": series_mean,
            "series__var_ale": series_var_ale,
            "series__var_epi": series_var_epi,
            "series__var_tot": series_var_tot,
            "series__mse_pt": series_mse_pt,
            "series__nll_pt": series_nll_pt,
            "series__nll_set": series_nll_set,
            "series__cov1": series_cov1,
            "series__cov2": series_cov2,
        }

        print(
            f"[test] MSE {out['mse']:.4f} | RMSE {out['rmse']:.4f} | "
            f"NLL(pt) {out['nll_pt']:.4f} | NLL(set) {out['nll_set']:.4f} | "
            f"Var(tot) {out['var_tot']:.4f} (ale {out['var_ale']:.4f}, epi {out['var_epi']:.4f}) | "
            f"Cov@1σ {out['cov1']:.3f} Cov@2σ {out['cov2']:.3f}"
        )

        if save_folder is not None:
            save_folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(save_folder / "test_metrics.npz", **out)

        return out

    @torch.no_grad()
    def eval_regression_stateful(self, model: Any, save_folder: Optional[Path] = None) -> Dict[str, Any]:
        """
        Stateful VRNN eval: filtering-style predict-then-update.

        Returns a FLAT dict of numpy arrays + python scalars (int/float), ready for np.savez.

        Keys are identical to eval_regression:
        Scalars:
            mse, rmse, nll_pt, nll_set, var_ale, var_epi, var_tot, cov1, cov2
        Series (prefixed with 'series__'):
            series__t           : (T,)
            series__x           : (T, N_t, D_x)
            series__y           : (T, N_t, D_y)
            series__mu_samps    : (T, K, N_t, D_y)
            series__var_samps   : (T, K, N_t, D_y)
            series__mean        : (T, N_t, D_y)
            series__var_ale     : (T, N_t, D_y)
            series__var_epi     : (T, N_t, D_y)
            series__var_tot     : (T, N_t, D_y)
            series__mse_pt      : (T, N_t)
            series__nll_pt      : (T, N_t)
            series__nll_set     : (T,)
            series__cov1        : (T,)
            series__cov2        : (T,)
        """
        args = self.args
        device = args.device
        K = int(getattr(args, "K_eval", 1))
        K_state = int(getattr(args, "K_state", 1))  # posterior samples for update_state; keep 1 unless you need otherwise

        model.eval()
        ds = SyntheticE1(T=args.T_eval, seed=args.seed_eval, N_t=args.N_t)
        loader = DataLoader(ds, batch_size=1, num_workers=0)

        # --- init filter state ---
        h = model.init_state(batch_size=1, device=device)

        # --- storage per time step (CPU tensors; convert once at end) ---
        ts: List[int] = []
        x_T: List[torch.Tensor] = []            # (N_t, D_x)
        y_T: List[torch.Tensor] = []            # (N_t, D_y)

        mu_samps_T: List[torch.Tensor] = []     # (K, N_t, D_y)
        var_samps_T: List[torch.Tensor] = []    # (K, N_t, D_y)

        mean_T: List[torch.Tensor] = []         # (N_t, D_y)
        var_ale_T: List[torch.Tensor] = []      # (N_t, D_y)
        var_epi_T: List[torch.Tensor] = []      # (N_t, D_y)
        var_tot_T: List[torch.Tensor] = []      # (N_t, D_y)

        mse_pt_T: List[torch.Tensor] = []       # (N_t,)
        nll_pt_T: List[torch.Tensor] = []       # (N_t,)
        nll_set_T: List[torch.Tensor] = []      # scalar tensor

        cov1_T: List[torch.Tensor] = []         # scalar
        cov2_T: List[torch.Tensor] = []         # scalar

        # --- scalar accumulators ---
        sum_mse = 0.0
        sum_rmse = 0.0
        sum_nll_pt_mean = 0.0
        sum_nll_set = 0.0
        sum_var_ale = 0.0
        sum_var_epi = 0.0
        sum_var_tot = 0.0
        sum_cov1 = 0.0
        sum_cov2 = 0.0
        n_steps = 0

        for x, y, t in loader:
            x = _ensure_BND(x.to(device))  # (1, N_t, D_x)
            y = _ensure_BND(y.to(device))  # (1, N_t, D_y)

            if x.ndim != 3 or y.ndim != 3:
                raise ValueError(f"Expected (B,N,D). Got x={x.shape}, y={y.shape}")
            B, N_t, D_y = y.shape
            if B != 1:
                raise ValueError(f"Online eval expects B=1; got B={B}")

            x_nt = x[0]  # (N_t, D_x)
            y_nt = y[0]  # (N_t, D_y)

            # -----------------------------
            # 1) PRIOR predictive samples
            # -----------------------------
            mu_samps_flat, logvar_samps_flat = model.predict(h_prev=h, x_t=x, K=K)  # (K, B*N_t, D_y)
            if mu_samps_flat.ndim != 3 or logvar_samps_flat.ndim != 3:
                raise ValueError(
                    f"model.predict must return (K,B*N_t,D_y). Got mu {mu_samps_flat.shape}, logvar {logvar_samps_flat.shape}"
                )
            if mu_samps_flat.shape != logvar_samps_flat.shape:
                raise ValueError(f"mu/logvar mismatch: {mu_samps_flat.shape} vs {logvar_samps_flat.shape}")
            if mu_samps_flat.shape[0] != K:
                raise ValueError(f"K mismatch: requested K={K}, got {mu_samps_flat.shape[0]}")
            if mu_samps_flat.shape[1] != B * N_t:
                raise ValueError(f"Expected B*N_t={B*N_t} in dim1, got {mu_samps_flat.shape[1]}")

            # reshape to per-point: (K, N_t, D_y) since B=1
            mu_samps = mu_samps_flat.reshape(K, N_t, D_y)
            logvar_samps = logvar_samps_flat.reshape(K, N_t, D_y)
            var_samps = torch.exp(logvar_samps).clamp_min(1e-12)

            # -----------------------------
            # 2) metrics (same as stateless)
            # -----------------------------
            mean, var_tot, var_ale, var_epi = moment_match(mu_samps, var_samps)          # (N_t, D_y)
            mse_per_point = (mean - y_nt).pow(2).mean(dim=-1)                            # (N_t,)
            rmse_per_point = torch.sqrt(mse_per_point.clamp_min(0.0))                    # (N_t,)

            nll_per_point = mixture_nll_per_point(y_nt, mu_samps, var_samps)             # (N_t,)
            nll_set = mixture_nll_joint_set(y_nt, mu_samps, var_samps, reduce="sum")     # scalar

            sigma = torch.sqrt(var_tot.clamp_min(1e-12))                                 # (N_t, D_y)
            err = (y_nt - mean).abs()
            cov1 = (err <= 1.0 * sigma).float().mean()                                   # scalar
            cov2 = (err <= 2.0 * sigma).float().mean()                                   # scalar

            # store (CPU tensors)
            ts.append(int(t.item()) if torch.is_tensor(t) else int(t))
            x_T.append(x_nt.detach().cpu())
            y_T.append(y_nt.detach().cpu())

            mu_samps_T.append(mu_samps.detach().cpu())
            var_samps_T.append(var_samps.detach().cpu())

            mean_T.append(mean.detach().cpu())
            var_ale_T.append(var_ale.detach().cpu())
            var_epi_T.append(var_epi.detach().cpu())
            var_tot_T.append(var_tot.detach().cpu())

            mse_pt_T.append(mse_per_point.detach().cpu())
            nll_pt_T.append(nll_per_point.detach().cpu())
            nll_set_T.append(nll_set.detach().cpu())

            cov1_T.append(cov1.detach().cpu())
            cov2_T.append(cov2.detach().cpu())

            # aggregate scalars (mean over points, then mean over time)
            sum_mse += float(mse_per_point.mean().item())
            sum_rmse += float(rmse_per_point.mean().item())
            sum_nll_pt_mean += float(nll_per_point.mean().item())
            sum_nll_set += float(nll_set.item())

            sum_var_ale += float(var_ale.mean().item())
            sum_var_epi += float(var_epi.mean().item())
            sum_var_tot += float(var_tot.mean().item())

            sum_cov1 += float(cov1.item())
            sum_cov2 += float(cov2.item())

            n_steps += 1

            # -----------------------------
            # 3) FILTER UPDATE (posterior)
            # -----------------------------
            h = model.update_state(h_prev=h, x_t=x, y_t=y, K=K_state)

        n_steps = max(1, n_steps)

        # ---- stack -> numpy ----
        series_t = np.asarray(ts, dtype=np.int64)
        series_x = torch.stack(x_T, dim=0).numpy()
        series_y = torch.stack(y_T, dim=0).numpy()

        series_mu_samps = torch.stack(mu_samps_T, dim=0).numpy()
        series_var_samps = torch.stack(var_samps_T, dim=0).numpy()

        series_mean = torch.stack(mean_T, dim=0).numpy()
        series_var_ale = torch.stack(var_ale_T, dim=0).numpy()
        series_var_epi = torch.stack(var_epi_T, dim=0).numpy()
        series_var_tot = torch.stack(var_tot_T, dim=0).numpy()

        series_mse_pt = torch.stack(mse_pt_T, dim=0).numpy()
        series_nll_pt = torch.stack(nll_pt_T, dim=0).numpy()
        series_nll_set = torch.stack(nll_set_T, dim=0).view(-1).numpy()

        series_cov1 = torch.stack(cov1_T, dim=0).view(-1).numpy()
        series_cov2 = torch.stack(cov2_T, dim=0).view(-1).numpy()

        out: Dict[str, Any] = {
            # scalars
            "mse": float(sum_mse / n_steps),
            "rmse": float(sum_rmse / n_steps),
            "nll_pt": float(sum_nll_pt_mean / n_steps),
            "nll_set": float(sum_nll_set / n_steps),
            "var_ale": float(sum_var_ale / n_steps),
            "var_epi": float(sum_var_epi / n_steps),
            "var_tot": float(sum_var_tot / n_steps),
            "cov1": float(sum_cov1 / n_steps),
            "cov2": float(sum_cov2 / n_steps),

            # series (flat keys)
            "series__t": series_t,
            "series__x": series_x,
            "series__y": series_y,
            "series__mu_samps": series_mu_samps,
            "series__var_samps": series_var_samps,
            "series__mean": series_mean,
            "series__var_ale": series_var_ale,
            "series__var_epi": series_var_epi,
            "series__var_tot": series_var_tot,
            "series__mse_pt": series_mse_pt,
            "series__nll_pt": series_nll_pt,
            "series__nll_set": series_nll_set,
            "series__cov1": series_cov1,
            "series__cov2": series_cov2,
        }

        print(
            f"[test][VRNN stateful] MSE {out['mse']:.4f} | RMSE {out['rmse']:.4f} | "
            f"NLL(pt) {out['nll_pt']:.4f} | NLL(set) {out['nll_set']:.4f} | "
            f"Var(tot) {out['var_tot']:.4f} (ale {out['var_ale']:.4f}, epi {out['var_epi']:.4f}) | "
            f"Cov@1σ {out['cov1']:.3f} Cov@2σ {out['cov2']:.3f}"
        )

        if save_folder is not None:
            save_folder = Path(save_folder)
            save_folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(save_folder / "test_metrics_stateful.npz", **out)

        return out

    @torch.no_grad()
    def eval_regression_ensemble(self, ens: DeepEnsemble) -> Dict[str, float]:
        args = self.args
        device = args.device

        for m in ens.members:
            m.eval()

        ds = SyntheticE1(T=args.T_eval, seed=args.seed_eval)
        loader = DataLoader(ds, batch_size=1, num_workers=0)

        mse = 0.0
        n = 0
        for x, y, _t in loader:
            x, y = x.to(device), y.to(device)
            outs = []
            for m in ens.members:
                yhat = m(x)  # [1,2]
                mu, _logvar = torch.chunk(yhat, 2, dim=-1)
                outs.append(mu)
            mu_mean = torch.stack(outs, dim=0).mean(dim=0)
            mse += F.mse_loss(mu_mean, y).item()
            n += 1

        mse = mse / max(1, n)
        print(f"[test][DeepEns] MSE {mse:.4f}")
        return {"mse": float(mse)}

    @torch.no_grad()
    def eval_latenttrack(self, lt: LatentTrack, enc: nn.Module, summ: nn.Module) -> Dict[str, float]:
        """Mirrors eval_latenttrack() in train_latenttrack.py."""
        args = self.args
        device = args.device

        lt.eval()
        enc.eval()
        summ.eval()

        ds = SyntheticE1(T=args.T_eval, seed=args.seed_eval)
        loader = DataLoader(ds, batch_size=1, num_workers=0)

        s_prev = summ.init_state(batch_size=1, device=device)

        mse = 0.0
        n = 0
        for x, y, _t in loader:
            x, y = x.to(device), y.to(device)

            mean, _var = lt.predict_mixture(s_prev, x, K=args.K_eval)
            mse += F.mse_loss(mean, y).item()

            e_t = enc(x, y)
            s_prev = summ(s_prev, e_t).detach()
            n += 1

        mse = mse / max(1, n)
        print(f"[test][LT] MSE {mse:.4f}")
        return {"mse": float(mse)}

    # -------------------- Public entrypoint --------------------

    def train(self) -> TrainReturn:
        """Dispatch based on args.model / args.model_name."""
        name = str(getattr(self.args, "model", getattr(self.args, "model_name", ""))).lower()
        if name in ["bbb"]:
            return self.train_bbb()
        if name in ["dssm"]:
            return self.train_dssm()
        if name in ["vrnn"]:
            return self.train_vrnn()
        if name in ["deepens", "deep_ensemble", "deep-ensemble", "deepens."]:
            return self.train_deep_ensemble()
        if name in ["mc-do", "mc_dropout", "mc-dropout", "mcdo"]:
            return self.train_mc_dropout()
        if name in ["ttt"]:
            return self.train_ttt()
        if name in ["lt", "latenttrack"]:
            return self.train_latenttrack()
        raise ValueError(f"Unknown model '{name}' (args.model={getattr(self.args,'model',None)})")

    # -------------------- Baselines (ported from train_baselines.py) --------------------

    def train_bbb(self) -> TrainReturn:
        args = self.args
        device = args.device
        seed = args.seed
        _seed_all(args.seed)

        save_path = args.save_path
        if save_path is not None:
            experiment = args.experiment
            model_name = "BBB"
            save_folder = os.path.join(save_path, experiment, "seed_" + str(seed), model_name)
        else:
            save_folder = None

        x_seq, y_seq = self.materialize_stream()
        x_seq = x_seq.to(device)
        y_seq = y_seq.to(device)
        T = x_seq.shape[0]

        model = BBBMLP(in_dim=1, hidden=args.hidden, out_dim=1).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

        K = args.K
        W = args.window
        S = args.stride
        N_t = args.N_t

        weighter = WindowWeighter(
            weighting=getattr(args, "weighting", "uniform"),
            recency_lambda=getattr(args, "recency_lambda", 1.0),
            surprise_alpha=getattr(args, "surprise_alpha", 1.0),
            ema_alpha=getattr(args, "ema_alpha", 0.9),
        )

        last_logs: Dict[str, float] = {}

        # DELETE ====================================================================================
        # with torch.no_grad():
        #     mu_w_prev = model.l1.mu_w.clone()
        # ===========================================================================================

        for ep in range(1, args.epochs + 1):

            # DELETE ========================================================================
            # with torch.no_grad():
            #     delta = (model.l1.mu_w - mu_w_prev).abs().mean().item()
            #     print(f"Δmu_w: {delta:.3e}")
            #     mu_w_prev.copy_(model.l1.mu_w)
            # ===============================================================================

            model.train()
            weighter.reset()
            logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
            n = 0

            for t in range(T):
                end = t + 1
                do_update = (end % S == 0) or (end == T)
                if not do_update:
                    continue

                start = max(0, end - W)
                L = end - start
                if L <= 0:
                    continue

                nlls: List[torch.Tensor] = []
                elbos: List[torch.Tensor] = []

                for u in range(start, end):
                    x_u = x_seq[u : u + 1]
                    y_u = y_seq[u : u + 1]

                    mu_u, logvar_u, kl_u = model(x=x_u, K=K)
                    var_u = torch.exp(logvar_u).clamp_min(1e-12)  # or eps from args
                    nll_u = 0.5 * (
                        math.log(2 * math.pi)
                        + torch.log(var_u)                         # == logvar_u after clamp
                        + (y_u - mu_u).pow(2) / var_u)
                       
                    # Expect either:
                    #   (A) nll_u: [K, N_t, D_y]
                    #   (B) nll_u: [N_t, D_y]   (when K==1 and you didn't keep the K dim)
                    D_y = model.out_dim if hasattr(model, "out_dim") else y_u.shape[-1]  # or just y_u.shape[-1]

                    if nll_u.dim() == 3 and nll_u.shape[0] == K and nll_u.shape[1] == N_t and nll_u.shape[2] == D_y:
                        # [K, N_t, D_y] -> scalar: mean over K, sum over N_t and D_y
                        nll_u = nll_u.sum(dim=-1).sum(dim=1).mean(dim=0)

                    elif nll_u.dim() == 2 and nll_u.shape[0] == N_t and nll_u.shape[1] == D_y:
                        # [N_t, D_y] -> scalar: sum over N_t and D_y (K implicitly 1)
                        assert args.K == 1, f"Got nll_u [N_t,D_y] but args.K={args.K}. Shape={tuple(nll_u.shape)}"
                        nll_u = nll_u.sum(dim=-1).sum(dim=0)

                    else:
                        raise AssertionError(
                            f"Unexpected nll_u shape. "
                            f"Got {tuple(nll_u.shape)}; expected [K,N_t,D_y]=[{args.K},{N_t},{D_y}] "
                            f"or [N_t,D_y]=[{N_t},{D_y}] when K==1."
                        )

                    if kl_u.dim() == 1:
                        assert kl_u.shape[0] in (1, N_t), f"kl_u batch mismatch: {tuple(kl_u.shape)} vs N_t={N_t}"
                        kl_u = kl_u.mean()
                    else:
                        assert kl_u.dim() == 0, f"Unexpected kl_u shape: {tuple(kl_u.shape)}"

                    elbo_u = -(nll_u + args.beta * kl_u)

                    nlls.append(nll_u)
                    elbos.append(elbo_u)

                    logs["nll"] += float(nll_u.item())
                    logs["kl"] += float(kl_u.item())
                    logs["elbo"] += float(elbo_u.item())
                    n += 1

                nlls_t = torch.stack(nlls, dim=0)  # [L]
                elbos_t = torch.stack(elbos, dim=0)  # [L]

                w = weighter.compute_weights(nlls_t.detach())
                den = torch.clamp(w.sum(), min=1e-8)
                w_norm = (w / den).to(device)

                total_elbo = (w_norm * elbos_t).sum()
                loss = -total_elbo

                opt.zero_grad(set_to_none=True)
                loss.backward()

                # DELETE THIS =================================================================
                # with torch.no_grad():
                #     gnorm = 0.0
                #     for p in model.parameters():
                #         if p.grad is not None:
                #             gnorm += p.grad.norm().item()
                # print(f"grad_norm={gnorm:.3e}, loss={loss.item():.4f}")
                # =============================================================================

                if getattr(args, "grad_clip", 0.0) > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

            # DELETE THIS =================================================================
            # with torch.no_grad():
            #     delta = (model.l1.mu_w - mu_w_prev).abs().mean().item()
            # print("Δmu_w:", delta)
            # mu_w_prev = model.l1.mu_w.detach().clone()
            # =============================================================================

            for k in logs:
                logs[k] /= max(1, n)
            print(f"[BBB][ep {ep}] ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")
            last_logs = logs

        if save_folder:
            save_folder = Path(save_folder)
            save_folder.mkdir(parents=True, exist_ok=True)
            model_path = save_folder.joinpath("model.pt")
            save_single(model_path, model, opt, args=args, metrics=last_logs, epoch=args.epochs)
            print(f"[BBB] Saved checkpoint: {save_folder}")

        test_metrics = self.eval_regression(model, save_folder)
        return TrainReturn(model=model, optimizer=opt, logs=last_logs, test_metrics=test_metrics, ckpt_path=save_folder)

    def train_dssm(self) -> TrainReturn:
        args = self.args
        device = args.device
        seed = args.seed
        _seed_all(seed)

        save_path = args.save_path
        if save_path is not None:
            experiment = args.experiment
            model_name = "DSSM"
            save_folder = os.path.join(save_path, experiment, "seed_" + str(seed), model_name)
        else:
            save_folder = None

        x_seq, y_seq = self.materialize_stream()
        x_seq = x_seq.to(device)
        y_seq = y_seq.to(device)
        T = x_seq.shape[0]

        model = DSSM(x_dim=1, y_dim=1, h_dim=args.state_dim, z_dim=args.z_dim).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

        W = args.window
        S = args.stride
        beta = float(getattr(args, "beta", 1.0))

        weighter = WindowWeighter(
            weighting=getattr(args, "weighting", "uniform"),
            recency_lambda=getattr(args, "recency_lambda", 1.0),
            surprise_alpha=getattr(args, "surprise_alpha", 1.0),
            ema_alpha=getattr(args, "ema_alpha", 0.9),
        )

        K_train = int(getattr(args, "K_elbo", getattr(args, "K", 1)))

        last_logs: Dict[str, float] = {}
        for ep in range(1, args.epochs + 1):
            model.train()
            weighter.reset()

            logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "loss": 0.0}
            n = 0

            for t in range(T):
                end = t + 1
                do_update = (end % S == 0) or (end == T)
                if not do_update:
                    continue

                start = max(0, end - W)
                L = end - start
                if L <= 0:
                    continue

                # -------------------------------
                # 1) recompute h_start (no grad)
                # -------------------------------
                with torch.no_grad():
                    h_prefix = model.init_state(batch_size=1, device=device)
                    for u in range(start):
                        x_u = x_seq[u : u + 1]
                        y_u = y_seq[u : u + 1]
                        h_prefix = model.update_state(h_prev=h_prefix, x_t=x_u, y_t=y_u, K=1)

                # -------------------------------
                # 2) training pass over window
                # -------------------------------
                h = h_prefix
                losses_u: List[torch.Tensor] = []
                nlls_u: List[float] = []

                for u in range(start, end):
                    x_u = x_seq[u : u + 1]
                    y_u = y_seq[u : u + 1]

                    loss_u, stats_u, h = model.elbo_step(
                        h_prev=h,
                        x_t=x_u,
                        y_t=y_u,
                        beta=beta,
                        K=K_train,
                    )
                    losses_u.append(loss_u)
                    nlls_u.append(float(stats_u.get("nll", 0.0)))

                    logs["nll"] += float(stats_u.get("nll", 0.0))
                    logs["kl"] += float(stats_u.get("kl", 0.0))
                    logs["loss"] += float(loss_u.item())
                    n += 1

                # weights from per-step nll (shape [L])
                nlls_t = torch.as_tensor(nlls_u, device=device, dtype=torch.float32)
                w = weighter.compute_weights(nlls_t.detach())
                w = w / torch.clamp(w.sum(), min=1e-8)  # normalized weights

                losses_t = torch.stack(losses_u, dim=0)  # [L]
                loss = (w * losses_t).sum()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                if getattr(args, "grad_clip", 0.0) > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

            for k in logs:
                logs[k] /= max(1, n)
            print(f"[DSSM][ep {ep}] Loss {logs['loss']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")
            last_logs = logs

        if save_folder:
            save_folder = Path(save_folder)
            save_folder.mkdir(parents=True, exist_ok=True)
            model_path = save_folder.joinpath("model.pt")
            save_single(model_path, model, opt, args=args, metrics=last_logs, epoch=args.epochs)
            print(f"[DSSM] Saved checkpoint: {save_folder}")

        test_metrics = self.eval_regression_stateful(model, save_folder=save_folder)
        return TrainReturn(model=model, optimizer=opt, logs=last_logs, test_metrics=test_metrics, ckpt_path=save_folder)


    def train_vrnn(self) -> TrainReturn:
        args = self.args
        device = args.device
        seed = args.seed
        _seed_all(seed)

        save_path = args.save_path
        if save_path is not None:
            experiment = args.experiment
            model_name = "VRNN"
            save_folder = os.path.join(save_path, experiment, "seed_" + str(seed), model_name)
        else:
            save_folder = None

        x_seq, y_seq = self.materialize_stream()
        x_seq = x_seq.to(device)
        y_seq = y_seq.to(device)
        T = x_seq.shape[0]

        model = VRNN(x_dim=1, y_dim=1, h_dim=args.state_dim, z_dim=args.z_dim).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

        W = args.window
        S = args.stride
        beta = float(getattr(args, "beta", 1.0))

        weighter = WindowWeighter(
            weighting=getattr(args, "weighting", "uniform"),
            recency_lambda=getattr(args, "recency_lambda", 1.0),
            surprise_alpha=getattr(args, "surprise_alpha", 1.0),
            ema_alpha=getattr(args, "ema_alpha", 0.9),
        )

        K_train = int(getattr(args, "K_elbo", getattr(args, "K", 1)))

        # # DELETE ============================================================
        # with torch.no_grad():
        #     prev_params = {n: p.clone() for n, p in model.named_parameters()}
        # # ===================================================================

        last_logs: Dict[str, float] = {}
        for ep in range(1, args.epochs + 1):
            model.train()
            weighter.reset()

            logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "loss": 0.0}
            n = 0

            for t in range(T):
                end = t + 1
                do_update = (end % S == 0) or (end == T)
                if not do_update:
                    continue

                start = max(0, end - W)
                L = end - start
                if L <= 0:
                    continue

                # -------------------------------
                # 1) recompute h_start (no grad)
                # -------------------------------
                with torch.no_grad():
                    h_prefix = model.init_state(batch_size=1, device=device)
                    for u in range(start):
                        x_u = x_seq[u : u + 1]
                        y_u = y_seq[u : u + 1]
                        # Just advance the state; no need to compute a loss here.
                        h_prefix = model.update_state(h_prev=h_prefix, x_t=x_u, y_t=y_u, K=1)

                # -------------------------------
                # 2) training pass over window
                # -------------------------------
                h = h_prefix
                losses_u: List[torch.Tensor] = []
                nlls_u: List[float] = []

                for u in range(start, end):
                    x_u = x_seq[u : u + 1]
                    y_u = y_seq[u : u + 1]

                    loss_u, stats_u, h = model.elbo_step(
                        h_prev=h,
                        x_t=x_u,
                        y_t=y_u,
                        beta=beta,
                        K=K_train,
                    )
                    losses_u.append(loss_u)
                    nlls_u.append(float(stats_u.get("nll", 0.0)))

                    logs["nll"] += float(stats_u.get("nll", 0.0))
                    logs["kl"] += float(stats_u.get("kl", 0.0))
                    logs["loss"] += float(loss_u.item())
                    n += 1

                # weights from per-step nll (shape [L])
                nlls_t = torch.as_tensor(nlls_u, device=device, dtype=torch.float32)
                w = weighter.compute_weights(nlls_t.detach())
                w = w / torch.clamp(w.sum(), min=1e-8)  # normalized weights on device

                losses_t = torch.stack(losses_u, dim=0)  # [L]
                loss = (w * losses_t).sum()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                if getattr(args, "grad_clip", 0.0) > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

            # # DELETE =======================================================
            # with torch.no_grad():
            #     delta = 0.0
            #     for m, p in model.named_parameters():
            #         delta += (p - prev_params[m]).abs().mean().item()
            #         prev_params[m].copy_(p)
            #     print(f"[VRNN][ep {ep}] mean |Δθ| = {delta:.3e}")
            # # ===============================================================

            for k in logs:
                logs[k] /= max(1, n)
            print(f"[VRNN][ep {ep}] Loss {logs['loss']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")
            last_logs = logs

        if save_folder:
            save_folder = Path(save_folder)
            save_folder.mkdir(parents=True, exist_ok=True)
            model_path = save_folder.joinpath("model.pt")
            save_single(model_path, model, opt, args=args, metrics=last_logs, epoch=args.epochs)
            print(f"[VRNN] Saved checkpoint: {save_folder}")

        test_metrics = self.eval_regression_stateful(model, save_folder=save_folder)
        return TrainReturn(model=model, optimizer=opt, logs=last_logs, test_metrics=test_metrics, ckpt_path=save_folder)


    def train_deep_ensemble(self) -> TrainReturn:
        args = self.args
        device = args.device
        seed = args.seed
        _seed_all(seed)

        save_path = args.save_path
        if save_path is not None:
            experiment = args.experiment
            model_name = "DeepEnsemble"
            save_folder = os.path.join(save_path, experiment, "seed_" + str(seed), model_name)
        else:
            save_folder = None

        x_seq, y_seq = self.materialize_stream()
        x_seq = x_seq.to(device)  # (T, N_t, D_x) in your new stream
        y_seq = y_seq.to(device)  # (T, N_t, D_y)
        T = x_seq.shape[0]

        # Each member outputs concatenated (mu, logvar): out_dim = 2*D_y
        # For E1 D_y=1 so out_dim=2 is correct.
        def ctor():
            return MLP(in_dim=1, hidden=args.hidden, out_dim=2, dropout_p=0.0)

        model = DeepEnsemble(ctor, M=args.M).to(device)

        # Single optimizer over ALL members (cleanest + identical to MC-DO structure)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

        W = args.window
        S = args.stride
        N_t = args.N_t

        weighter = WindowWeighter(
            weighting=getattr(args, "weighting", "uniform"),
            recency_lambda=getattr(args, "recency_lambda", 1.0),
            surprise_alpha=getattr(args, "surprise_alpha", 1.0),
            ema_alpha=getattr(args, "ema_alpha", 0.9),
        )

        def _member_nll_scalar(m: nn.Module, x_u: torch.Tensor, y_u: torch.Tensor) -> torch.Tensor:
            """
            x_u: (1,N_t,D_x) ; y_u: (1,N_t,D_y)
            returns scalar NLL = sum_{i=1..N_t} sum_{d=1..D_y} NLL(y|mu,logvar)
            """
            x_u = _ensure_BND(x_u)
            y_u = _ensure_BND(y_u)

            B, N, D_x = x_u.shape
            _, N2, D_y = y_u.shape
            assert B == 1 and N == N2, f"x_u {x_u.shape}, y_u {y_u.shape}"

            x2d = x_u.reshape(B * N, D_x)  # (N_t, D_x)
            y2d = y_u.reshape(B * N, D_y)  # (N_t, D_y)

            out = m(x2d)  # (N_t, 2*D_y)
            if out.shape[-1] != 2 * D_y:
                raise AssertionError(f"Expected member out_dim={2*D_y}, got {tuple(out.shape)}")

            mu, logvar = torch.chunk(out, 2, dim=-1)  # (N_t,D_y) each

            # stability (optional but safe)
            # logvar = logvar.clamp(min=-20.0, max=20.0)

            var = torch.exp(logvar).clamp_min(1e-12)

            nll_mat = 0.5 * (
                math.log(2 * math.pi)
                + torch.log(var)
                + (y2d - mu).pow(2) / var
            )  # (N_t, D_y)

            # scalar per time step u
            return nll_mat.sum(dim=-1).sum(dim=0)

        last_logs: Dict[str, float] = {}

        for ep in range(1, args.epochs + 1):
            model.train()
            weighter.reset()

            logs: Dict[str, float] = {"nll": 0.0}
            n = 0  # number of u's processed (same as MC-DO)

            for t in range(T):
                end = t + 1
                do_update = (end % S == 0) or (end == T)
                if not do_update:
                    continue

                start = max(0, end - W)
                L = end - start
                if L <= 0:
                    continue

                # 1) build per-u ensemble-averaged NLLs (WITH grad)
                nlls: List[torch.Tensor] = []  # length L, each scalar tensor

                for u in range(start, end):
                    x_u = x_seq[u : u + 1]
                    y_u = y_seq[u : u + 1]

                    # per-member scalar NLLs (each has grad)
                    nll_members_u = []
                    for m in model.members:
                        nll_members_u.append(_member_nll_scalar(m, x_u, y_u))

                    # average across members (this is the ensemble analogue of MC-DO averaging across K)
                    nll_u = torch.stack(nll_members_u, dim=0).mean(dim=0)  # scalar tensor (grad-enabled)
                    nlls.append(nll_u)

                    logs["nll"] += float(nll_u.item())
                    n += 1

                nlls_t = torch.stack(nlls, dim=0)  # (L,) grad-enabled

                # 2) weights computed from detached vector (identical to MC-DO)
                w = weighter.compute_weights(nlls_t.detach())
                den = torch.clamp(w.sum(), min=1e-8)
                w_norm = (w / den).to(device)

                # 3) weighted loss (grad flows into members through nlls_t only)
                loss = (w_norm * nlls_t).sum()

                opt.zero_grad(set_to_none=True)
                loss.backward()
                if getattr(args, "grad_clip", 0.0) > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()
                # print(f"Δθ_mean_abs={((torch.cat([p.detach().flatten() for p in model.parameters()]) - getattr(model,'_prev_theta', torch.cat([p.detach().flatten() for p in model.parameters()]))).abs().mean().item()):.3e}"); model._prev_theta = torch.cat([p.detach().flatten() for p in model.parameters()]).clone()


            for k in logs:
                logs[k] /= max(1, n)
            print(f"[DeepEns][ep {ep}] NLL {logs['nll']:.4f}")
            last_logs = logs

        if save_folder:
            save_folder = Path(save_folder)
            save_folder.mkdir(parents=True, exist_ok=True)
            model_path = save_folder.joinpath("model.pt")
            save_single(model_path, model, opt, args=args, metrics=last_logs, epoch=args.epochs)
            print(f"[DeepEns] Saved checkpoint: {save_folder}")

        # unified eval (requires DeepEnsemble.predict to return (mu_samps, logvar_samps))
        test_metrics = self.eval_regression(model, save_folder)
        return TrainReturn(model=model, optimizer=opt, logs=last_logs, test_metrics=test_metrics, ckpt_path=save_folder)



    def train_mc_dropout(self) -> TrainReturn:
        args = self.args
        device = args.device
        seed = args.seed
        _seed_all(seed)

        save_path = args.save_path
        if save_path is not None:
            experiment = args.experiment
            model_name = "MC-DO"
            save_folder = os.path.join(save_path, experiment, "seed_" + str(seed), model_name)
        else:
            save_folder = None

        x_seq, y_seq = self.materialize_stream()
        x_seq = x_seq.to(device)
        y_seq = y_seq.to(device)
        T = x_seq.shape[0]

        base = MLP(in_dim=1, hidden=args.hidden, out_dim=2, dropout_p=args.dropout_p).to(device)
        model = MCDropoutNet(base, p=args.dropout_p).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

        K = args.K
        W = args.window
        S = args.stride
        N_t = args.N_t

        weighter = WindowWeighter(
            weighting=getattr(args, "weighting", "uniform"),
            recency_lambda=getattr(args, "recency_lambda", 1.0),
            surprise_alpha=getattr(args, "surprise_alpha", 1.0),
            ema_alpha=getattr(args, "ema_alpha", 0.9),
        )

        last_logs: Dict[str, float] = {}

        # DELETE ====================================================================================
        # with torch.no_grad():
        #     mu_w_prev = model.l1.mu_w.clone()
        # ===========================================================================================

        for ep in range(1, args.epochs + 1):

            # DELETE ========================================================================
            # with torch.no_grad():
            #     delta = (model.l1.mu_w - mu_w_prev).abs().mean().item()
            #     print(f"Δmu_w: {delta:.3e}")
            #     mu_w_prev.copy_(model.l1.mu_w)
            # ===============================================================================

            model.train()
            weighter.reset()
            logs: Dict[str, float] = {"nll": 0.0}
            n = 0

            for t in range(T):
                end = t + 1
                do_update = (end % S == 0) or (end == T)
                if not do_update:
                    continue

                start = max(0, end - W)
                L = end - start
                if L <= 0:
                    continue

                nlls: List[torch.Tensor] = []

                for u in range(start, end):
                    x_u = x_seq[u : u + 1]
                    y_u = y_seq[u : u + 1]

                    mu_u, logvar_u = model(x=x_u, K=K)
                    var_u = torch.exp(logvar_u).clamp_min(1e-12)  # or eps from args
                    nll_u = 0.5 * (
                        math.log(2 * math.pi)
                        + torch.log(var_u)                         # == logvar_u after clamp
                        + (y_u - mu_u).pow(2) / var_u)
                       
                    # Expect either:
                    #   (A) nll_u: [K, N_t, D_y]
                    #   (B) nll_u: [N_t, D_y]   (when K==1 and you didn't keep the K dim)
                    D_y = model.out_dim if hasattr(model, "out_dim") else y_u.shape[-1]  # or just y_u.shape[-1]

                    if nll_u.dim() == 3 and nll_u.shape[0] == K and nll_u.shape[1] == N_t and nll_u.shape[2] == D_y:
                        # [K, N_t, D_y] -> scalar: mean over K, sum over N_t and D_y
                        nll_u = nll_u.sum(dim=-1).sum(dim=1).mean(dim=0)

                    elif nll_u.dim() == 2 and nll_u.shape[0] == N_t and nll_u.shape[1] == D_y:
                        # [N_t, D_y] -> scalar: sum over N_t and D_y (K implicitly 1)
                        assert args.K == 1, f"Got nll_u [N_t,D_y] but args.K={args.K}. Shape={tuple(nll_u.shape)}"
                        nll_u = nll_u.sum(dim=-1).sum(dim=0)

                    else:
                        raise AssertionError(
                            f"Unexpected nll_u shape. "
                            f"Got {tuple(nll_u.shape)}; expected [K,N_t,D_y]=[{args.K},{N_t},{D_y}] "
                            f"or [N_t,D_y]=[{N_t},{D_y}] when K==1."
                        )

                    nlls.append(nll_u)

                    logs["nll"] += float(nll_u.item())
                    n += 1

                nlls_t = torch.stack(nlls, dim=0)  # [L]

                w = weighter.compute_weights(nlls_t.detach())
                den = torch.clamp(w.sum(), min=1e-8)
                w_norm = (w / den).to(device)

                loss = (w_norm * nlls_t).sum()

                opt.zero_grad(set_to_none=True)
                loss.backward()

                # DELETE THIS =================================================================
                # with torch.no_grad():
                #     gnorm = 0.0
                #     for p in model.parameters():
                #         if p.grad is not None:
                #             gnorm += p.grad.norm().item()
                # print(f"grad_norm={gnorm:.3e}, loss={loss.item():.4f}")
                # =============================================================================

                if getattr(args, "grad_clip", 0.0) > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

            # DELETE THIS =================================================================
            # with torch.no_grad():
            #     delta = (model.l1.mu_w - mu_w_prev).abs().mean().item()
            # print("Δmu_w:", delta)
            # mu_w_prev = model.l1.mu_w.detach().clone()
            # =============================================================================

            for k in logs:
                logs[k] /= max(1, n)
            print(f"[MC-DO][ep {ep}] NLL {logs['nll']:.4f}")
            last_logs = logs

        if save_folder:
            save_folder = Path(save_folder)
            save_folder.mkdir(parents=True, exist_ok=True)
            model_path = save_folder.joinpath("model.pt")
            save_single(model_path, model, opt, args=args, metrics=last_logs, epoch=args.epochs)
            print(f"[MC-DO] Saved checkpoint: {save_folder}")

        test_metrics = self.eval_regression(model, save_folder)
        return TrainReturn(model=model, optimizer=opt, logs=last_logs, test_metrics=test_metrics, ckpt_path=save_folder)

    def train_ttt(self) -> TrainReturn:
        args = self.args
        device = args.device
        _seed_all(args.seed)

        x_seq, y_seq = self.materialize_stream()
        x_seq = x_seq.to(device)
        y_seq = y_seq.to(device)
        T = x_seq.shape[0]

        base = MLP(in_dim=1, hidden=args.hidden, out_dim=1, dropout_p=0.0).to(device)
        model = TTTWrapper(base, steps=args.ttt_steps, lr=args.ttt_lr).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

        W = args.window
        S = args.stride

        weighter = WindowWeighter(
            weighting=getattr(args, "weighting", "uniform"),
            recency_lambda=getattr(args, "recency_lambda", 1.0),
            surprise_alpha=getattr(args, "surprise_alpha", 1.0),
            ema_alpha=getattr(args, "ema_alpha", 0.9),
        )

        last_logs: Dict[str, float] = {}
        for ep in range(1, args.epochs + 1):
            model.train()
            weighter.reset()

            logs: Dict[str, float] = {"mse": 0.0}
            n = 0

            for t in range(T):
                end = t + 1
                do_update = (end % S == 0) or (end == T)
                if not do_update:
                    continue

                start = max(0, end - W)
                L = end - start
                if L <= 0:
                    continue

                mses: List[torch.Tensor] = []
                for u in range(start, end):
                    x_u = x_seq[u : u + 1]
                    y_u = y_seq[u : u + 1]
                    yhat = model.base(x_u)
                    mses.append(F.mse_loss(yhat, y_u))

                mses_t = torch.stack(mses, dim=0)  # [L]
                w = weighter.compute_weights(mses_t.detach())
                den = torch.clamp(w.sum(), min=1e-8)
                w_norm = (w / den).to(device)

                # Training loss is weighted MSE on base params
                opt.zero_grad(set_to_none=True)
                loss = (w_norm * mses_t).sum()
                loss.backward()
                if getattr(args, "grad_clip", 0.0) > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                opt.step()

                logs["mse"] += float(loss.item())
                n += L

            logs["mse"] /= max(1, n)
            print(f"[TTT][ep {ep}] MSE {logs['mse']:.4f}")
            last_logs = logs

        ckpt_path: Optional[Path] = None
        if getattr(args, "save", False):
            run_dir = Path(args.save_dir) if getattr(args, "save_dir", "") else self._default_run_dir()
            run_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = self._ckpt_path(run_dir, tag="final")
            save_single(ckpt_path, model, opt, args=args, metrics=last_logs, epoch=args.epochs)
            print(f"[TTT] Saved checkpoint: {ckpt_path}")

        test_metrics = self.eval_regression(model.base)
        return TrainReturn(model=model, optimizer=opt, logs=last_logs, test_metrics=test_metrics, ckpt_path=ckpt_path)

    # -------------------- LatentTrack --------------------

    def train_latenttrack(self) -> TrainReturn:
        args = self.args
        device = args.device
        seed = args.seed
        _seed_all(seed)

        structured = bool(getattr(args, "structured", False))
        save_path = getattr(args, "save_path", None)
        if save_path is not None:
            experiment = args.experiment
            model_name = "LT"
            save_folder = os.path.join(save_path, experiment, "seed_" + str(seed), model_name)
            save_folder = save_folder + "_structured" if structured else save_folder + "_unstructured"
        else:
            save_folder = None

        # --- stream: (T, N_t, Dx), (T, N_t, Dy) ---
        x_seq, y_seq = self.materialize_stream()
        x_seq = x_seq.to(device)
        y_seq = y_seq.to(device)
        T = x_seq.shape[0]

        x_dim = int(getattr(args, "x_dim", x_seq.shape[-1]))
        y_dim = int(getattr(args, "y_dim", y_seq.shape[-1]))

        enc_dim = int(getattr(args, "enc_dim", 32))
        h_dim = int(getattr(args, "state_dim", 64))
        z_dim = int(getattr(args, "z_dim", 8))

        K_train = int(getattr(args, "K_train", getattr(args, "K", 1)))
        beta = float(getattr(args, "beta", 1.0))
        kl_mc = int(getattr(args, "kl_mc", 1))

        predictor = predictor_template(
            x_dim=x_dim,
            y_dim=y_dim,
            hidden_dim=int(getattr(args, "pred_hidden", 64)),
        )
        for p in predictor.parameters():
            p.requires_grad_(False)
        predictor.eval()
        # do NOT .to(device)
        # do NOT add to optimizer

        # Build Enc + Summarizer explicitly (so you can also save them separately),
        # but *inject* them into LT so LT's methods use the same modules.

        # enc = Enc(x_dim=x_dim, y_dim=y_dim, enc_dim=enc_dim).to(device)
        # summ = GRUSummarizer(in_dim=enc_dim, hidden_dim=h_dim).to(device)

        lt = LatentTrack(
            h_dim=h_dim,
            x_dim=x_dim,
            y_dim=y_dim,
            z_dim=z_dim,
            K=K_train,
            hyper_hidden_dim=int(getattr(args, "hyper_hidden_dim", 128)),
            enc_dim=enc_dim,
            predictor=predictor,
            lt_head_only=bool(getattr(args, "lt_head_only", False)),
            structured=structured,
            kl_mc=kl_mc,
        ).to(device)

        opt = torch.optim.Adam(lt.parameters(), lr=args.lr)

        W = int(getattr(args, "window", 256))
        S = int(getattr(args, "stride", 1))

        weighter = WindowWeighter(
            weighting=getattr(args, "weighting", "uniform"),
            recency_lambda=getattr(args, "recency_lambda", 1.0),
            surprise_alpha=getattr(args, "surprise_alpha", 1.0),
            ema_alpha=getattr(args, "ema_alpha", 0.9),
        )

        last_logs: Dict[str, float] = {}
        for ep in range(1, args.epochs + 1):
            lt.train()
            weighter.reset()

            logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "loss": 0.0}
            n = 0

            for t in range(T):
                end = t + 1
                do_update = (end % S == 0) or (end == T)
                if not do_update:
                    continue

                start = max(0, end - W)
                L = end - start
                if L <= 0:
                    continue

                # -------------------------------
                # 1) recompute s_start (no grad)
                # -------------------------------
                with torch.no_grad():
                    h_prefix = lt.summ.init_state(batch_size=1, device=device)  # (1,B,H)
                    for u in range(start):
                        x_u = _ensure_BND(x_seq[u : u + 1])  # (1,N,Dx)
                        y_u = _ensure_BND(y_seq[u : u + 1])  # (1,N,Dy)
                        h_prefix = lt.update_state(h_prefix, x_u, y_u)

                # -------------------------------
                # 2) training pass over window
                # -------------------------------
                h_prev = h_prefix
                losses_u: List[torch.Tensor] = []
                nlls_u: List[float] = []

                for u in range(start, end):
                    x_u = _ensure_BND(x_seq[u : u + 1])
                    y_u = _ensure_BND(y_seq[u : u + 1])

                    loss_u, stats_u, h_curr = lt.elbo_step(h_prev, x_u, y_u, beta=beta)

                    losses_u.append(loss_u)
                    nlls_u.append(float(stats_u.get("nll", 0.0)))

                    logs["nll"] += float(stats_u.get("nll", 0.0))
                    logs["kl"] += float(stats_u.get("kl", 0.0))
                    logs["loss"] += float(loss_u.item())
                    n += 1

                    h_prev = h_curr

                # weights from per-step nll (shape [L])
                nlls_t = torch.as_tensor(nlls_u, device=device, dtype=torch.float32)
                w = weighter.compute_weights(nlls_t.detach())
                w = w / torch.clamp(w.sum(), min=1e-8)

                losses_t = torch.stack(losses_u, dim=0)  # [L]
                loss = (w * losses_t).sum()

                # # DELETE =========================================================================
                # print("pre enc w:",   next(lt.enc.parameters()).detach().view(-1)[0].item())
                # print("pre summ w:",  next(lt.summ.parameters()).detach().view(-1)[0].item())
                # print("pre hyper w:", next(lt.hyper.parameters()).detach().view(-1)[0].item())

                # print("pre post w:",  next(lt.posterior.parameters()).detach().view(-1)[0].item())
                # if structured:
                #     print("pre trans w:", next(lt.transition.parameters()).detach().view(-1)[0].item())
                # else:
                #     print("pre prior w:", next(lt.prior.parameters()).detach().view(-1)[0].item())
                # # =================================================================================

                opt.zero_grad(set_to_none=True)

                loss.backward()
                if getattr(args, "grad_clip", 0.0) > 0:
                    nn.utils.clip_grad_norm_(list(lt.parameters()), args.grad_clip,
                    )
                opt.step()

                # # DELETE ======================================================================
                # print("post enc w:",   next(lt.enc.parameters()).detach().view(-1)[0].item())
                # print("post summ w:",  next(lt.summ.parameters()).detach().view(-1)[0].item())
                # print("post hyper w:", next(lt.hyper.parameters()).detach().view(-1)[0].item())

                # print("post post w:",  next(lt.posterior.parameters()).detach().view(-1)[0].item())
                # if structured:
                #     print("post trans w:", next(lt.transition.parameters()).detach().view(-1)[0].item())
                # else:
                #     print("post prior w:", next(lt.prior.parameters()).detach().view(-1)[0].item())
                # # ==============================================================================

            for k in logs:
                logs[k] /= max(1, n)

            print(f"[LT][ep {ep}] Loss {logs['loss']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")
            last_logs = logs

        if save_folder:
            save_folder = Path(save_folder)
            save_folder.mkdir(parents=True, exist_ok=True)
            model_path = save_folder / "model.pt"
            save_single(model_path, lt, opt, args=args,
            metrics=last_logs, epoch=args.epochs,
            extra={"model": "latenttrack", "structured": structured},
            )
            print(f"[LT] Saved model: {model_path}")

        # Stateful eval should handle LT directly (see patch below)
        test_metrics = self.eval_regression_stateful(lt, save_folder=save_folder)

        return TrainReturn(
            model=lt,
            optimizer=opt,
            logs=last_logs,
            test_metrics=test_metrics,
            ckpt_path=Path(save_folder) if save_folder else None,
        )


if __name__ == "__main__":
    from types import SimpleNamespace

    def run(model: str, **kw):
        args = SimpleNamespace(model=model, **COMMON, **kw)
        ret = Trainer(args).train()
        print(f"[SMOKE][{model}] train_logs={ret.logs} test={ret.test_metrics} ckpt={ret.ckpt_path}")
        return ret

    # Pick one:
    model = "lt_unstruct"  # "deep_ensemble" | "mc_dropout" | "dssm" | "vrnn" | "lt_unstruct" | "lt_struct" | "bbb"

    COMMON = dict(
    experiment="smoke_test",
    T=20,
    T_eval=25,
    seed=0,
    seed_eval=123,
    K_eval=3,
    device="cuda" if torch.cuda.is_available() else "cpu",
    lr=1e-3,
    epochs=1,
    window=4,
    stride=2,
    weighting="suprise",
    recency_lambda=0.75,
    surprise_alpha=0.8,
    ema_alpha=0.9,
    beta=1.0,
    save_path="results",
    K=5,
    N_t=9,
    )

    if model == "bbb":
        run("bbb", hidden=64)

    elif model == "deep_ensemble":
        run("deep_ensemble", hidden=64, M=6)

    elif model == "mc_dropout":
        run("mc_dropout", hidden=64, dropout_p=0.1)

    elif model == "dssm":
        run("dssm", state_dim=64, z_dim=8)

    elif model == "vrnn":
        run("vrnn", state_dim=64, z_dim=8)

    elif model == "lt_unstruct":
        run(
            "latenttrack",
            algo="exact",
            structured=False,
            kl_mc=1,
            lt_state_dim=64,
            lt_z_dim=8,
            enc_dim=32,
            lt_hidden_dim=64,
        )

    elif model == "lt_struct":
        run(
            "latenttrack",
            algo="exact",
            structured=True,
            kl_mc=1,
            lt_state_dim=64,
            lt_z_dim=8,
            enc_dim=32,
            lt_hidden_dim=64,
        )

    else:
        raise ValueError(f"Unknown model selector: {model}")


