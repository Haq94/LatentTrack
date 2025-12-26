# training/trainer.py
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

# --- MUST be set before importing torch/numpy/matplotlib ---
os.environ.setdefault("MPLBACKEND", "Agg")             # avoid Qt backend
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")  # avoid OMP Error #15 hard-exit
os.environ.setdefault("OMP_NUM_THREADS", "1")          # optional
os.environ.setdefault("MKL_NUM_THREADS", "1")          # optional

import json
import numpy as np
import torch
import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from types import SimpleNamespace

import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader


# -------------------- Models / data (same imports as the scripts) --------------------

from data.synthetic_e1 import SyntheticE1
from data.jena_climate import JenaClimate
from utils.checkpoint import  save_single
from utils.weights import WindowWeighter
from utils.config_loader import load_common, load_all_models
from utils.gen_config_e1_synthetic import create_synthetic_e1_config_json
from utils.gen_config_jena_climate import create_jena_climate_config_json
from utils.model_builders import build_model_from_cfg
from utils.beta_schedule import BetaSchedule
from utils.gen_figs import save_update_loss_curve
from utils.general import _ensure_BND, _seed_all
from utils.metrics import moment_match, mixture_nll_joint_set, mixture_nll_per_point
from utils.trainer_return import TrainReturn
from utils.param_counter import count_parameters, count_test_parameters


class Trainer:
    """Unified trainer for streaming regression experiments.

    - Supports LatentTrack and all baselines.
    - Keeps the existing update logic downstream (do not touch).
    """

    def __init__(
        self,
        config_path: Optional[Path] = None,
        model_list: Optional[List[str]] = None,
        auto_gen: bool = True,
        save_dir: Optional[str] = None,
        data_set: Optional[str] = None,
        double: Optional[bool] = True,
    ):
        # -----------------------------------------------------------
        # 0) pick default config dir, save path, and experiment name
        # -----------------------------------------------------------
        self.config_path = Path(config_path) if config_path is not None else Path("configs") / "e1_synthetic"
        self.save_dir = save_dir
        self.exp_name = data_set
        self.double = double

        # --------------------------------------------
        # 1) auto-generate configs if needed
        # --------------------------------------------

        if auto_gen:
            common_fp = self.config_path / "common.json"
            path_logic = (not self.config_path.exists()) or (not common_fp.exists())
            if path_logic and data_set == "synthetic_e1":
                create_synthetic_e1_config_json(out_dir=str(self.config_path))
            elif path_logic and data_set == "jena_climate": 
                create_jena_climate_config_json(out_dir=str(self.config_path))

        # --------------------------------------------
        # 2) load common + model configs
        # --------------------------------------------
        self.common_dict = load_common(self.config_path / "common.json")

        all_model_dict = load_all_models(self.config_path)
        if model_list is None or len(model_list) == 0:
            self.model_dict = all_model_dict
        else:
            self.model_dict = {}
            for m in model_list:
                self.model_dict[m] = all_model_dict[m]

        # --------------------------------------------
        # 3) Create args
        # --------------------------------------------
        self._create_run_cfgs()

        # --------------------------------------------
        # 4) Create save folder
        # --------------------------------------------

        self._save_folder(data_set=data_set)

    # -------------------- helpers --------------------

    def _print_param_count(self, model, cfg):
        model_name = cfg.config_stem
        if self._cfg_get(cfg, "config_stem") == "LT_structured":
            exclude_substrings = ["prior"] 
        elif self._cfg_get(cfg, "config_stem") == "LT_unstructured":
            exclude_substrings = ["posterior", "transition"]
        elif model_name == "DSSM":
            exclude_substrings = ["post_net"]
        else:
            exclude_substrings = []
        
        total_param_count = count_parameters(model=model)
        test_param_count = count_test_parameters(model=model, exclude_substrings=exclude_substrings)

        print(f"{model_name} Total Parameter Count: {total_param_count}")
        print(f"{model_name} Test Parameter Count: {test_param_count}")

    def _save_folder(self, data_set):
        save_dir = getattr(self, "save_dir", None)
        experiment = data_set if data_set is not None else self.common_dict.get("experiment", "experiment")

        if save_dir is not None:
            save_path_p = Path(save_dir)

            # --- make experiment folder unique at the EXPERIMENT level ---
            save_folder = save_path_p / experiment
            if save_folder.exists():
                n = 1
                while (save_path_p / f"{experiment}_({n})").exists():
                    n += 1
                experiment = f"{experiment}_({n})"
                save_folder = save_path_p / experiment
        else:
            save_folder = None

        self.save_folder = save_folder if save_folder is not None else None


    def _create_run_cfgs(self) -> None:
        """
        Build:
        - self.run_cfgs: List[Dict[str, Any]] merged run dicts (one per model)

        Strict policy:
        - No defaults. Missing keys must raise an error.
        - common.json is nested {data, train, eval} and is flattened here.
        - Model configs must already use the exact downstream field names.
        """

        cd = self.common_dict
        data_dict = cd.get("data", {}) or {}
        train_dict = cd.get("train", {}) or {}
        eval_dict = cd.get("eval", {}) or {}

        # ---- flatten common.json inline ----
        common_flat: Dict[str, Any] = {"experiment": cd.get("experiment", "")}

        # data
        if "N_t" not in data_dict:
            raise KeyError("common.json missing data.N_t")
        if "x_dim" not in data_dict:
            raise KeyError("common.json missing data.x_dim")
        if "y_dim" not in data_dict:
            raise KeyError("common.json missing data.y_dim")

        common_flat["N_t"] = int(data_dict["N_t"])
        common_flat["x_dim"] = int(data_dict["x_dim"])
        common_flat["y_dim"] = int(data_dict["y_dim"])

        # train / eval are copied as-is (strict)
        common_flat.update(train_dict)
        common_flat.update(eval_dict)

        # ---- strict common requirements used broadly by trainer ----
        required_common = ["T", "epochs", "window", "stride", "lr", "seed"]
        missing_common = [k for k in required_common if k not in common_flat]
        if missing_common:
            raise KeyError(
                f"common.json missing required train/eval keys: {missing_common}. "
                f"Found keys={sorted(common_flat.keys())}"
            )

        # ---- build run cfgs ----
        self.run_cfgs = {}

        for stem, mcfg in self.model_dict.items():
            if not isinstance(mcfg, dict):
                raise TypeError(f"Model config '{stem}' must be a dict, got {type(mcfg)}")

            if "model_name" not in mcfg:
                raise KeyError(f"Model config '{stem}' missing required key 'model_name'")

            run_cfg = dict(common_flat)
            run_cfg.update(mcfg)  # model overrides common
            run_cfg["config_stem"] = stem

            # ---- strict per-model requirements (minimal but useful) ----
            # (These are the keys your downstream train_* almost certainly touches.)
            model_name = str(run_cfg["model_name"])
            if model_name == "BBB":
                req = ["hidden"]
            elif model_name == "DSSM":
                req = ["state_dim", "z_dim", "embed_dim", "mlp_dim"]
            elif model_name == "VRNN":
                req = ["state_dim", "z_dim", "latent_dim", "hidden_dim"]
            elif model_name == "DeepEns":
                req = ["hidden", "M"]
            elif model_name == "MC-DO":
                req = ["hidden", "dropout_p"]
            elif model_name == "LT":
                # LT always needs these; structured additionally needs kl_mc (if your LT ctor expects it)
                req = ["structured", "enc_dim", "state_dim", "z_dim", "pred_hidden", "hyper_hidden_dim", "lt_head_only"]
                if bool(run_cfg.get("structured")):
                    # If you truly want strict, require kl_mc for structured.
                    req += ["kl_mc"]
            else:
                raise ValueError(f"Unknown model_name '{model_name}' in config '{stem}'")

            missing = [k for k in req if k not in run_cfg]
            if missing:
                raise KeyError(
                    f"Config '{stem}' (model_name={model_name}) missing required keys: {missing}. "
                    f"Keys present={sorted(run_cfg.keys())}"
                )

            self.run_cfgs[stem] = SimpleNamespace(**run_cfg)


    @staticmethod
    def _cfg_get(cfg, key: str, default=None):
        """Works for dict configs or argparse/SimpleNamespace configs."""
        if cfg is None:
            return default
        if isinstance(cfg, dict):
            return cfg.get(key, default)
        return getattr(cfg, key, default)


    def _epoch_seed(self, cfg, ep: int, jump: int = 1) -> int:
        """Deterministic new stream per epoch."""
        return int(self._cfg_get(cfg, "seed", 0)) + (ep - 1) * jump

    # -------------------- Data helpers --------------------

    def _dataset_name(self, cfg) -> str:
        # Prefer an explicit cfg field if you add it; fallback to self.exp_name
        ds = str(self._cfg_get(cfg, "data_set", self._cfg_get(cfg, "dataset", self.exp_name or ""))).lower()
        return ds

    def _make_dataset(self, cfg, *, split: str, T: int | None = None, seed: int | None = None):
        ds_name = self._dataset_name(cfg)

        if ds_name in ("synthetic_e1", "synthetic", "e1"):
            T = int(T if T is not None else self._cfg_get(cfg, "T"))
            seed = int(seed if seed is not None else self._cfg_get(cfg, "seed", 0))
            N_t = int(self._cfg_get(cfg, "N_t", 1))
            return SyntheticE1(T=T, seed=seed, N_t=N_t, double=self.double)

        if ds_name in ("jena_climate", "jena"):
            root = str(self._cfg_get(cfg, "jena_root", self._cfg_get(cfg, "root", "data/jena_climate")))
            target_col = str(self._cfg_get(cfg, "jena_target_col", self._cfg_get(cfg, "target_col", "T (degC)")))
            drop_cols = tuple(self._cfg_get(cfg, "jena_drop_cols", self._cfg_get(cfg, "drop_cols", ("Date Time",))))
            horizon = int(self._cfg_get(cfg, "jena_horizon", self._cfg_get(cfg, "horizon", 1)))
            downsample = int(self._cfg_get(cfg, "jena_downsample", self._cfg_get(cfg, "downsample", 1)))
            standardize = bool(self._cfg_get(cfg, "jena_standardize", self._cfg_get(cfg, "standardize", True)))

            train_frac = float(self._cfg_get(cfg, "train_split_frac", self._cfg_get(cfg, "split_frac", 0.7)))
            N_t = int(self._cfg_get(cfg, "N_t", 1))

            mode = "train" if str(split).lower() == "train" else "eval"

            return JenaClimate(
                root=root,
                mode=mode,
                train_frac=train_frac,
                target_col=target_col,
                drop_cols=drop_cols,
                horizon=horizon,
                N_t=N_t,
                downsample=downsample,
                standardize=standardize,
                double=self.double,
            )

        raise ValueError(f"Unknown dataset '{ds_name}'. Expected synthetic_e1 or jena_climate.")



    def materialize_stream(self, cfg, *, T: int | None = None, seed: int | None = None, split: str = "train"):
        """
        Materialize one stream:
        x_seq: (T, N_t, D_x)
        y_seq: (T, N_t, D_y)
        For Jena: materializes first T sets from the chosen split.
        """
        ds_name = self._dataset_name(cfg)
        N_t = int(self._cfg_get(cfg, "N_t", 1))

        # Synthetic uses T/seed directly; Jena uses split + optional truncation T
        if ds_name in ("synthetic_e1", "synthetic", "e1"):
            T = int(T if T is not None else self._cfg_get(cfg, "T"))
        else:
            # For Jena, "T" means "number of yielded sets to take"
            T = int(T if T is not None else self._cfg_get(cfg, "T"))

        seed = int(seed if seed is not None else self._cfg_get(cfg, "seed", 0))

        ds = self._make_dataset(cfg, split=split, T=T, seed=seed)
        loader = DataLoader(ds, batch_size=1, num_workers=0)

        xs, ys = [], []
        for i, batch in enumerate(loader):
            # batch can be (x,y,t) or (x,y,t,reg_id)
            if len(batch) < 3:
                raise ValueError(f"Expected batch of len>=3, got len={len(batch)}")
            x, y, _t = batch[0], batch[1], batch[2]

            x = _ensure_BND(x)  # (1,N_t,Dx)
            y = _ensure_BND(y)  # (1,N_t,Dy)
            xs.append(x.squeeze(0))
            ys.append(y.squeeze(0))

            if len(xs) >= T:
                break

        if len(xs) == 0:
            raise RuntimeError(f"materialize_stream got 0 batches. dataset={ds_name}, split={split}, T={T}")

        x_seq = torch.stack(xs, dim=0)
        y_seq = torch.stack(ys, dim=0)
        return x_seq, y_seq


    # def materialize_stream(self, cfg, *, T: int | None = None, seed: int | None = None):
    #     """
    #     Materialize one stream:
    #     x_seq: (T, N_t, D_x)
    #     y_seq: (T, N_t, D_y)
    #     """
    #     T = int(T if T is not None else self._cfg_get(cfg, "T"))
    #     seed = int(seed if seed is not None else self._cfg_get(cfg, "seed", 0))
    #     N_t = int(self._cfg_get(cfg, "N_t", 1))

    #     ds = SyntheticE1(T=T, seed=seed, N_t=N_t)
    #     loader = DataLoader(ds, batch_size=1, num_workers=0)

    #     xs, ys = [], []
    #     for x, y, _t in loader:
    #         x = _ensure_BND(x)  # (1,N_t,Dx)
    #         y = _ensure_BND(y)  # (1,N_t,Dy)
    #         xs.append(x.squeeze(0))
    #         ys.append(y.squeeze(0))

    #     x_seq = torch.stack(xs, dim=0)
    #     y_seq = torch.stack(ys, dim=0)
    #     return x_seq, y_seq

    # -------------------- Eval helpers (mirrors scripts) --------------------

    @torch.no_grad()
    def eval_regression_static(self, model: nn.Module, save_folder: Path | None, eval_cfg=None) -> Dict[str, Any]:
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
        cfg = eval_cfg  # dict or namespace

        device = self._cfg_get(cfg, "device", "cuda" if torch.cuda.is_available() else "cpu")
        T_eval = cfg.T_eval
        seed_eval = cfg.seed_eval
        N_t = cfg.N_t
        K_eval = cfg.K_eval
        print_every = cfg.print_every

        # DeepEnsemble uses M regardless; others use K_eval
        K = int(getattr(model, "M", K_eval))

        model.eval()
        # Jena: we only support train/eval. Treat anything non-train as eval.
        eval_split = str(self._cfg_get(cfg, "eval_split", "eval")).lower()
        split = "train" if eval_split == "train" else "eval"
        ds = self._make_dataset(cfg, split=split, T=T_eval, seed=seed_eval)
        loader = DataLoader(ds, batch_size=1, num_workers=0)
        try:
            num_data = len(loader.dataset)
        except (TypeError, AttributeError):
            # This triggers if __len__ is not implemented 
            # or the object doesn't support it
            num_data = T_eval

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

        reg_ids: List[int] = []  # only populated if dataset provides regimes

        for batch in loader:
            # batch can be (x,y,t) or (x,y,t,reg_id)
            if len(batch) < 3:
                raise ValueError(f"Expected batch len>=3, got len={len(batch)}")
            x, y, t = batch[0], batch[1], batch[2]
            reg_id = batch[3] if len(batch) >= 4 else None

            t_i = int(t.item()) if torch.is_tensor(t) else int(t)

            if t_i > T_eval:
                break

            if reg_id is not None:
                reg_ids.append(int(reg_id.item()) if torch.is_tensor(reg_id) else int(reg_id))

            if (t_i % print_every) == 0:
                print(f"[{cfg.config_stem}][EVAL] t = {t_i}/{num_data}")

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
            ts.append(int(t_i) if torch.is_tensor(t) else int(t))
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

        # If the dataset provides regime labels (SyntheticE1), store them as a per-step series.
        if len(reg_ids) == len(ts) and len(reg_ids) > 0:
            out["series__regime_id"] = np.asarray(reg_ids, dtype=np.int64)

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
    def eval_regression_stateful(self, model: nn.Module, save_folder: Path | None, eval_cfg=None) -> Dict[str, Any]:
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
        cfg = eval_cfg

        device = self._cfg_get(cfg, "device", "cuda" if torch.cuda.is_available() else "cpu")
        T_eval = cfg.T_eval
        seed_eval = cfg.seed_eval
        N_t = cfg.N_t
        K_eval = cfg.K_eval
        print_every = cfg.print_every

        model.eval()
        # Jena: we only support train/eval. Treat anything non-train as eval.
        eval_split = str(self._cfg_get(cfg, "eval_split", "eval")).lower()
        split = "train" if eval_split == "train" else "eval"
        ds = self._make_dataset(cfg, split=split, T=T_eval, seed=seed_eval)
        loader = DataLoader(ds, batch_size=1, num_workers=0)
        try:
            num_data = len(loader.dataset)
        except (TypeError, AttributeError):
            # This triggers if __len__ is not implemented 
            # or the object doesn't support it
            num_data = T_eval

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

        reg_ids: List[int] = []  # only populated if dataset provides regimes

        for batch in loader:
            # batch can be (x,y,t) or (x,y,t,reg_id)
            if len(batch) < 3:
                raise ValueError(f"Expected batch len>=3, got len={len(batch)}")
            x, y, t = batch[0], batch[1], batch[2]
            reg_id = batch[3] if len(batch) >= 4 else None

            t_i = int(t.item()) if torch.is_tensor(t) else int(t)

            if t_i > T_eval:
                break

            if reg_id is not None:
                reg_ids.append(int(reg_id.item()) if torch.is_tensor(reg_id) else int(reg_id))

            if (t_i % print_every) == 0:
                print(f"[{cfg.config_stem}][EVAL] t = {t_i}/{num_data}")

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
            mu_samps_flat, logvar_samps_flat = model.predict(h_prev=h, x_t=x, K=K_eval)  # (K, B*N_t, D_y)
            if mu_samps_flat.ndim != 3 or logvar_samps_flat.ndim != 3:
                raise ValueError(
                    f"model.predict must return (K,B*N_t,D_y). Got mu {mu_samps_flat.shape}, logvar {logvar_samps_flat.shape}"
                )
            if mu_samps_flat.shape != logvar_samps_flat.shape:
                raise ValueError(f"mu/logvar mismatch: {mu_samps_flat.shape} vs {logvar_samps_flat.shape}")
            if mu_samps_flat.shape[0] != K_eval:
                raise ValueError(f"K mismatch: requested K={K_eval}, got {mu_samps_flat.shape[0]}")
            if mu_samps_flat.shape[1] != B * N_t:
                raise ValueError(f"Expected B*N_t={B*N_t} in dim1, got {mu_samps_flat.shape[1]}")

            # reshape to per-point: (K, N_t, D_y) since B=1
            mu_samps = mu_samps_flat.reshape(K_eval, N_t, D_y)
            logvar_samps = logvar_samps_flat.reshape(K_eval, N_t, D_y)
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
            ts.append(int(t_i) if torch.is_tensor(t) else int(t))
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
            h = model.update_state(h_prev=h, x_t=x, y_t=y, K=K_eval)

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

        # If the dataset provides regime labels (SyntheticE1), store them as a per-step series.
        if len(reg_ids) == len(ts) and len(reg_ids) > 0:
            out["series__regime_id"] = np.asarray(reg_ids, dtype=np.int64)


        print(
            f"[test][VRNN stateful] MSE {out['mse']:.4f} | RMSE {out['rmse']:.4f} | "
            f"NLL(pt) {out['nll_pt']:.4f} | NLL(set) {out['nll_set']:.4f} | "
            f"Var(tot) {out['var_tot']:.4f} (ale {out['var_ale']:.4f}, epi {out['var_epi']:.4f}) | "
            f"Cov@1σ {out['cov1']:.3f} Cov@2σ {out['cov2']:.3f}"
        )

        if save_folder is not None:
            save_folder = Path(save_folder)
            save_folder.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(save_folder / "test_metrics.npz", **out)

        return out

    # -------------------- Public entrypoint --------------------

    def train(self):
        """Dispatch based on self.run_cfg.keys()"""
        results = {}
        for model_key in self.run_cfgs.keys():
            if model_key in ["VRNN", "DSSM", "LT_structured", "LT_unstructured"]:
                out = self.train_stateful(model_key=model_key)
            elif model_key in ["MC-DO", "DeepEns", "BBB"]:
                out = self.train_static(model_key=model_key)
            else:
                raise ValueError(f"Unknown model {model_key}")
            # Store results
            results[model_key] = out
    
    # ======================= TRAIN STATIC =======================================
    
    def train_static(self, model_key: str, double: Optional[bool] = True) -> TrainReturn:
        """
        Unified training loop for *static* baselines:
        - "MC-DO"   (MC Dropout)
        - "DeepEns" (Deep Ensemble)
        - "BBB"     (Bayes-by-Backprop)

        Uses identical update cadence:
        - iterate t=1..T
        - update when (t % stride == 0) or t == T
        - loss computed on a trailing window of length <= window
        - window weights from WindowWeighter (computed on detached per-u NLL vector)
        """
        if model_key not in self.run_cfgs:
            raise KeyError(f"Unknown stem '{model_key}'. Available: {list(self.run_cfgs.keys())}")
        cfg = self.run_cfgs.get(model_key)
        if cfg is None:
            raise KeyError(f"run_cfgs has no entry for model_key='{model_key}'")

        model_name = str(getattr(cfg, "model_name", model_key))
        if model_name not in ("MC-DO", "DeepEns", "BBB"):
            raise ValueError(f"train_static_baseline only supports MC-DO/DeepEns/BBB, got model_name={model_name}")

        double = self.double
        device = "cuda" if torch.cuda.is_available() else "cpu"
        seed = int(cfg.seed)
        _seed_all(seed)

        save_folder = getattr(self, "save_folder", None)
        model_name = str(getattr(cfg, "model_name", model_key))

        if save_folder is not None:
            save_folder = Path(save_folder)
            save_folder = save_folder / f"seed_{seed}" / model_name
        else:
            save_folder = None

        # IMPORTANT: build from the merged run cfg so x_dim/y_dim/N_t are available.
        # cfg is a SimpleNamespace; build_model_from_cfg expects a dict.
        model = build_model_from_cfg(vars(cfg)).to(device)
        if double:
            model = model.double()
        opt = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))

        # Print parameter count
        self._print_param_count(model, cfg)

        K = int(getattr(cfg, "K_train", 1))       # used by MC-DO + BBB; ignored by DeepEns
        W = int(cfg.window)
        S = int(cfg.stride)
        N_t = int(cfg.N_t)
        
        # beta schedule config (defaults keep old behavior)
        beta_kind = str(getattr(cfg, "beta_scheduler", "constant")).lower()
        beta_max  = float(getattr(cfg, "beta_max", 1.0))  # keep cfg.beta as "beta_max"
        warmup_updates = int(getattr(cfg, "beta_warmup_update", 0))
        beta_min = float(getattr(cfg, "beta_min", 0.0))
        sigmoid_k = float(getattr(cfg, "beta_sigmoid_k", 10.0))

        beta_scheduler = BetaSchedule(
            kind=beta_kind,
            beta_max=beta_max,
            warmup_updates=warmup_updates,
            beta_min=beta_min,
            sigmoid_k=sigmoid_k,
        )

        weighter = WindowWeighter(
            weighting=getattr(cfg, "weighting", "uniform"),
            recency_lambda=getattr(cfg, "recency_lambda", 1.0),
            surprise_alpha=getattr(cfg, "surprise_alpha", 1.0),
            ema_alpha=getattr(cfg, "ema_alpha", 0.9),
            double=double,
        )

        # ----------------- bookkeeping -----------------
        last_logs: Dict[str, float] = {}
        trace = {"step": [], "loss": [], "nll": []}
        if model_name == "BBB":
            trace.update({"kl": [], "elbo": []})

        update_step = 0

        for ep in range(1, int(cfg.epochs) + 1):
            x_seq, y_seq = self.materialize_stream(cfg, seed=self._epoch_seed(cfg, ep))
            x_seq = x_seq.to(device)
            y_seq = y_seq.to(device)
            T = x_seq.shape[0]

            model.train()
            weighter.reset()

            logs: Dict[str, float] = {"nll": 0.0}
            if model_name == "BBB":
                logs.update({"kl": 0.0, "elbo": 0.0})

            n = 0  # counts number of u's processed (matches your other static loops)

            for t in range(T):
                end = t + 1
                do_update = (end % S == 0) or (end == T)
                if not do_update:
                    continue

                start = max(0, end - W)
                L = end - start
                if L <= 0:
                    continue

                # collect per-u scalars WITH grad
                nlls: List[torch.Tensor] = []
                kls: List[torch.Tensor] = []      # BBB only
                elbos: List[torch.Tensor] = []    # BBB only
                beta_u = beta_scheduler(update_step)

                for u in range(start, end):
                    x_u = x_seq[u : u + 1]  # (1,N_t,Dx)
                    y_u = y_seq[u : u + 1]  # (1,N_t,Dy)

                    if model_name == "DeepEns":
                        K_eff = int(getattr(model, "M", K))   # for DeepEns, "K" is really M
                        mu_u, logvar_u = model(x=x_u, K=K_eff)

                        var_u = torch.exp(logvar_u).clamp_min(1e-12)
                        nll_u = 0.5 * (
                            math.log(2 * math.pi)
                            + torch.log(var_u)
                            + (y_u - mu_u).pow(2) / var_u
                        )

                        D_y = model.out_dim if hasattr(model, "out_dim") else y_u.shape[-1]
                        # expect (K_eff, N_t, D_y)
                        if nll_u.dim() == 3 and nll_u.shape[0] == K_eff and nll_u.shape[1] == N_t and nll_u.shape[2] == D_y:
                            nll_u = nll_u.sum(dim=-1).sum(dim=1).mean(dim=0)  # scalar
                        else:
                            raise AssertionError(f"Unexpected nll_u shape for DeepEns. Got {tuple(nll_u.shape)}")

                    elif model_name == "MC-DO":
                        mu_u, logvar_u = model(x=x_u, K=K)
                        var_u = torch.exp(logvar_u).clamp_min(1e-12)
                        nll_u = 0.5 * (
                            math.log(2 * math.pi)
                            + torch.log(var_u)
                            + (y_u - mu_u).pow(2) / var_u
                        )

                        D_y = model.out_dim if hasattr(model, "out_dim") else y_u.shape[-1]
                        if nll_u.dim() == 3 and nll_u.shape[0] == K and nll_u.shape[1] == N_t and nll_u.shape[2] == D_y:
                            nll_u = nll_u.sum(dim=-1).sum(dim=1).mean(dim=0)  # scalar
                        elif nll_u.dim() == 2 and nll_u.shape[0] == N_t and nll_u.shape[1] == D_y:
                            assert K == 1, f"Got nll_u [N_t,D_y] but K_train={K}. Shape={tuple(nll_u.shape)}"
                            nll_u = nll_u.sum(dim=-1).sum(dim=0)  # scalar
                        else:
                            raise AssertionError(
                                f"Unexpected nll_u shape for MC-DO. Got {tuple(nll_u.shape)}; "
                                f"expected [{K},{N_t},{D_y}] or [{N_t},{D_y}] when K==1."
                            )

                    else:
                        # BBB
                        mu_u, logvar_u, kl_u = model(x=x_u, K=K)
                        var_u = torch.exp(logvar_u).clamp_min(1e-12)
                        nll_u = 0.5 * (
                            math.log(2 * math.pi)
                            + torch.log(var_u)
                            + (y_u - mu_u).pow(2) / var_u
                        )

                        D_y = model.out_dim if hasattr(model, "out_dim") else y_u.shape[-1]
                        if nll_u.dim() == 3 and nll_u.shape[0] == K and nll_u.shape[1] == N_t and nll_u.shape[2] == D_y:
                            nll_u = nll_u.sum(dim=-1).sum(dim=1).mean(dim=0)  # scalar
                        elif nll_u.dim() == 2 and nll_u.shape[0] == N_t and nll_u.shape[1] == D_y:
                            assert K == 1, f"Got nll_u [N_t,D_y] but K_train={K}. Shape={tuple(nll_u.shape)}"
                            nll_u = nll_u.sum(dim=-1).sum(dim=0)  # scalar
                        else:
                            raise AssertionError(
                                f"Unexpected nll_u shape for BBB. Got {tuple(nll_u.shape)}; "
                                f"expected [{K},{N_t},{D_y}] or [{N_t},{D_y}] when K==1."
                            )

                        # kl_u should be scalar in your BBBMLP; handle robustly anyway
                        if kl_u.dim() == 1:
                            kl_u = kl_u.mean()
                        else:
                            assert kl_u.dim() == 0, f"Unexpected kl_u shape: {tuple(kl_u.shape)}"

                        elbo_u = -(nll_u + beta_u * kl_u)

                        kls.append(kl_u)
                        elbos.append(elbo_u)

                        logs["kl"] += float(kl_u.item())
                        logs["elbo"] += float(elbo_u.item())

                    nlls.append(nll_u)
                    logs["nll"] += float(nll_u.item())
                    n += 1

                nlls_t = torch.stack(nlls, dim=0)  # (L,) grad-enabled

                # compute weights from detached nll vector (identical to your current loops)
                w = weighter.compute_weights(nlls_t.detach())
                den = torch.clamp(w.sum(), min=1e-8)
                w_norm = (w / den).to(device)

                if model_name == "BBB":
                    kls_t = torch.stack(kls, dim=0)     # (L,) scalars
                    # loss is negative ELBO: sum w*(nll + beta*kl)
                    loss = (w_norm * (nlls_t + beta_u * kls_t)).sum()
                else:
                    loss = (w_norm * nlls_t).sum()

                # logging/trace (per update)
                if (update_step % int(getattr(cfg, "print_every", 10)) == 0) or (end == T):
                    nll_u_mean = float(nlls_t.mean().item())
                    if model_name == "BBB":
                        kl_u_mean = float(torch.stack(kls).mean().item()) if len(kls) else float("nan")
                        elbo_u_mean = float(torch.stack(elbos).mean().item()) if len(elbos) else float("nan")
                        print(
                            f"[{model_key}] ep={ep}/{cfg.epochs} t={end}/{T} upd={update_step} "
                            f"loss={float(loss.item()):.4f} nll={nll_u_mean:.4f} kl={kl_u_mean:.4f} elbo={elbo_u_mean:.4f}"
                        )
                    else:
                        print(
                            f"[{model_key}] ep={ep}/{cfg.epochs} t={end}/{T} upd={update_step} "
                            f"loss={float(loss.item()):.4f} nll={nll_u_mean:.4f}"
                        )

                trace["step"].append(float(update_step))
                trace["loss"].append(float(loss.item()))
                trace["nll"].append(float(nlls_t.mean().item()))
                if model_name == "BBB":
                    trace["kl"].append(float(torch.stack(kls).mean().item()))
                    trace["elbo"].append(float(torch.stack(elbos).mean().item()))
                update_step += 1

                # optimize
                opt.zero_grad(set_to_none=True)
                loss.backward()
                if float(getattr(cfg, "grad_clip", 0.0)) > 0:
                    nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
                opt.step()

            # epoch logs
            for k in logs:
                logs[k] /= max(1, n)

            if model_name == "BBB":
                print(f"[{model_key}][ep {ep}] NLL {logs['nll']:.4f} | KL {logs['kl']:.4f} | ELBO {logs['elbo']:.4f}")
            else:
                print(f"[{model_key}][ep {ep}] NLL {logs['nll']:.4f}")

            last_logs = logs

        # save
        if save_folder:
            save_folder = Path(save_folder)
            save_folder.mkdir(parents=True, exist_ok=True)
            model_path = save_folder.joinpath("model.pt")
            # Save meta-data
            meta = {
            "experiment": getattr(cfg, "experiment", ""),
            "seed": int(getattr(cfg, "seed", 0)),
            "model_name": model_name,
            "model_key": model_key,
            "K_train": int(getattr(cfg, "K_train", 1)),
            "K_eval": int(getattr(cfg, "K_eval", getattr(cfg, "K", 1))),
            "T": int(getattr(cfg, "T", 0)),
            "T_eval": int(getattr(cfg, "T_eval", getattr(cfg, "T", 0))),
            "N_t": int(getattr(cfg, "N_t", 1)),
            }
            (save_folder / "run_meta.json").write_text(json.dumps(meta, indent=2))
            # Save loss curve for diagnostic
            save_update_loss_curve(Path(save_folder), trace, fname_stem="loss_curve_updates",
                                title=f"{model_key} per-update diagnostics")
            # Save model.pt
            save_single(model_path, model, opt, args=cfg, metrics=last_logs, epoch=int(cfg.epochs))
            print(f"[{model_key}] Saved checkpoint: {save_folder}")

        test_metrics = self.eval_regression_static(model, save_folder, eval_cfg=cfg)
        return TrainReturn(model=model, optimizer=opt, logs=last_logs, test_metrics=test_metrics, ckpt_path=save_folder)


    # ======================= TRAIN STATEFUL =====================================
    
    def train_stateful(self, model_key: str) -> TrainReturn:
        """
        One training loop for ALL stateful models, with 3 styles:
        - "exact":  rolling-window recompute each stride update (your current LT-style)
        - "chunk":  TBPTT inside a window, optimizer steps every S (Algorithm 3)
        - "approx": micro-steps every S + window-end TBPTT replay (Algorithm 4)

        Expected model API:
        init_state(batch_size, device) -> h
        update_state(h_prev, x_t, y_t, K=1) -> h_next
        elbo_step(h_prev, x_t, y_t, beta, K) -> (loss, stats, h_next)
        """
        if model_key not in self.run_cfgs:
            raise KeyError(f"Unknown stem '{model_key}'. Available: {list(self.run_cfgs.keys())}")
        cfg = self.run_cfgs.get(model_key)
        if cfg is None:
            raise KeyError(f"run_cfgs has no entry for model_key='{model_key}'")

        double = self.double
        device = "cuda" if torch.cuda.is_available() else "cpu"
        seed = int(getattr(cfg, "seed", 0))
        _seed_all(seed)

        # ---------------- save folder ----------------
        save_folder = getattr(self, "save_folder", None)
        model_name = str(getattr(cfg, "model_name", model_key))
        structured = bool(getattr(cfg, "structured", False))

        if save_folder is not None:
            save_folder = Path(save_folder)
            save_folder = save_folder / f"seed_{seed}" / model_name
            if "LT" in model_name.upper() or "LATENTTRACK" in model_name.lower() or hasattr(cfg, "structured"):
                save_folder = Path(str(save_folder) + ("_structured" if structured else "_unstructured"))
        else:
            save_folder = None

        # ---------------- hyperparams ----------------
        K_train = int(getattr(cfg, "K_train", 1))
        
        # beta schedule config (defaults keep old behavior)
        beta_kind = str(getattr(cfg, "beta_scheduler", "constant")).lower()
        beta_max  = float(getattr(cfg, "beta_max", 1.0))  # keep cfg.beta as "beta_max"
        warmup_updates = int(getattr(cfg, "beta_warmup_update", 0))
        beta_min = float(getattr(cfg, "beta_min", 0.0))
        sigmoid_k = float(getattr(cfg, "beta_sigmoid_k", 10.0))

        beta_scheduler = BetaSchedule(
            kind=beta_kind,
            beta_max=beta_max,
            warmup_updates=warmup_updates,
            beta_min=beta_min,
            sigmoid_k=sigmoid_k,
        )

        lr = float(getattr(cfg, "lr", 1e-3))
        grad_clip = float(getattr(cfg, "grad_clip", 0.0))
        print_every = int(getattr(cfg, "print_every", 10))

        # rolling/chunk window + stride
        W = int(getattr(cfg, "window", 256))
        S = int(getattr(cfg, "stride", 1))

        # training style selector
        train_style = str(getattr(cfg, "training_style", getattr(cfg, "train_style", "exact"))).lower()
        train_style = train_style.replace("-", "_").strip()
        if train_style in ("exact", "rolling", "rolling_window"):
            train_style = "exact"
        elif train_style in ("chunk", "chunk_stride", "tbptt"):
            train_style = "chunk"
        elif train_style in ("approx", "approx_stride", "approximate", "approximate_stride"):
            train_style = "approx"
        else:
            raise ValueError(f"Unknown training_style='{train_style}'. Use exact|chunk|approx.")

        # ---------------- model/opt ----------------
        model = build_model_from_cfg(vars(cfg)).to(device)
        if double:
            model = model.double()
        opt = torch.optim.Adam(model.parameters(), lr=lr)

        # Print parameter count
        self._print_param_count(model, cfg)

        # ---------------- weighting ----------------
        weighter = WindowWeighter(
            weighting=getattr(cfg, "weighting", "uniform"),
            recency_lambda=getattr(cfg, "recency_lambda", 1.0),
            surprise_alpha=getattr(cfg, "surprise_alpha", 1.0),
            ema_alpha=getattr(cfg, "ema_alpha", 0.9),
            double=double,
        )

        last_logs: Dict[str, float] = {}
        trace = {"step": [], "loss": [], "nll": [], "kl": []}
        update_step = 0

        # ===================== helpers ======================

        def _weights_from_nlls(nlls_list: List[float]) -> torch.Tensor:
            # returns normalized weights on device, shape [L]
            nlls_t = torch.as_tensor(nlls_list, device=device, dtype=torch.float64)
            w = weighter.compute_weights(nlls_t.detach())
            w = w / torch.clamp(w.sum(), min=1e-8)
            return w

        # ===================== training =====================
        for ep in range(1, int(getattr(cfg, "epochs", 1)) + 1):
            model.train()
            weighter.reset()

            # New stream each epoch
            x_seq, y_seq = self.materialize_stream(cfg, seed=self._epoch_seed(cfg, ep))
            x_seq = x_seq.to(device)
            y_seq = y_seq.to(device)
            T = int(x_seq.shape[0])

            logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "loss": 0.0}
            n = 0

            # -------------------------------------------------
            # STYLE 1: EXACT (rolling window replay every stride)
            # -------------------------------------------------
            if train_style == "exact":
                for t in range(T):
                    end = t + 1
                    do_update = (end % S == 0) or (end == T)
                    if not do_update:
                        continue

                    start = max(0, end - W)
                    L = end - start
                    if L <= 0:
                        continue

                    # 1) recompute prefix state up to `start` with *current* params (no grad)
                    with torch.no_grad():
                        h_prefix = model.init_state(batch_size=1, device=device)
                        for u in range(start):
                            x_u = _ensure_BND(x_seq[u : u + 1])
                            y_u = _ensure_BND(y_seq[u : u + 1])
                            h_prefix = model.update_state(h_prefix, x_u, y_u, K=1)

                    # 2) replay window with grad
                    h_prev = h_prefix
                    losses_u: List[torch.Tensor] = []
                    nlls_u: List[float] = []
                    kls_u: List[float] = []
                    beta_u = beta_scheduler(update_step)

                    for u in range(start, end):
                        x_u = _ensure_BND(x_seq[u : u + 1])
                        y_u = _ensure_BND(y_seq[u : u + 1])

                        loss_u, stats_u, h_curr = model.elbo_step(h_prev=h_prev, x_t=x_u, y_t=y_u, beta=beta_u, K=K_train)

                        losses_u.append(loss_u)
                        nlls_u.append(float(stats_u.get("nll", 0.0)))
                        kls_u.append(float(stats_u.get("kl", 0.0)))

                        logs["nll"] += float(stats_u.get("nll", 0.0))
                        logs["kl"] += float(stats_u.get("kl", 0.0))
                        logs["loss"] += float(loss_u.item())
                        n += 1
                        h_prev = h_curr

                    w = _weights_from_nlls(nlls_u)                  # [L]
                    loss = (w * torch.stack(losses_u, dim=0)).sum() # scalar

                    if (update_step % print_every == 0) or (end == T):
                        print(
                            f"[{cfg.config_stem}][{train_style}] ep={ep}/{cfg.epochs} t={end}/{T} upd={update_step} "
                            f"loss={float(loss.item()):.4f} "
                            f"nll={float(np.mean(nlls_u)) if nlls_u else float('nan'):.4f} "
                            f"kl={float(np.mean(kls_u)) if kls_u else float('nan'):.4f}"
                        )

                    trace["step"].append(float(update_step))
                    trace["loss"].append(float(loss.item()))
                    trace["nll"].append(float(np.mean(nlls_u) if nlls_u else 0.0))
                    trace["kl"].append(float(np.mean(kls_u) if kls_u else 0.0))
                    update_step += 1

                    opt.zero_grad(set_to_none=True)
                    loss.backward()
                    if grad_clip > 0:
                        nn.utils.clip_grad_norm_(list(model.parameters()), grad_clip)
                    opt.step()

            # -------------------------------------------------
            # STYLE 2: CHUNK (TBPTT inside window; stride updates)
            # -------------------------------------------------
            elif train_style == "chunk":
                t0 = 0
                h = model.init_state(batch_size=1, device=device)

                losses_acc: List[torch.Tensor] = []
                nlls_acc: List[float] = []
                kls_acc: List[float] = []

                for t in range(T):
                    x_t = _ensure_BND(x_seq[t : t + 1])
                    y_t = _ensure_BND(y_seq[t : t + 1])

                    beta_u = beta_scheduler(update_step)
                    loss_t, stats_t, h = model.elbo_step(h, x_t, y_t, beta=beta_u, K=K_train)

                    losses_acc.append(loss_t)
                    nlls_acc.append(float(stats_t.get("nll", 0.0)))
                    kls_acc.append(float(stats_t.get("kl", 0.0)))

                    logs["nll"] += float(stats_t.get("nll", 0.0))
                    logs["kl"] += float(stats_t.get("kl", 0.0))
                    logs["loss"] += float(loss_t.item())
                    n += 1

                    # stride update inside the chunk (but not at the window end)
                    in_window = (t - t0 + 1)
                    do_stride_update = (in_window % S == 0) and (in_window < W)
                    do_window_end = (in_window == W) or (t == T - 1)

                    if do_stride_update or do_window_end:
                        w = _weights_from_nlls(nlls_acc)  # [L]
                        loss = (w * torch.stack(losses_acc, dim=0)).sum()

                        if (update_step % print_every == 0) or do_window_end:
                            print(
                                f"[{cfg.config_stem}][{train_style}] ep={ep}/{cfg.epochs} t={t+1}/{T} upd={update_step} "
                                f"loss={float(loss.item()):.4f} "
                                f"nll={float(np.mean(nlls_acc)) if nlls_acc else float('nan'):.4f} "
                                f"kl={float(np.mean(kls_acc)) if kls_acc else float('nan'):.4f}"
                            )

                        trace["step"].append(float(update_step))
                        trace["loss"].append(float(loss.item()))
                        trace["nll"].append(float(np.mean(nlls_acc) if nlls_acc else 0.0))
                        trace["kl"].append(float(np.mean(kls_acc) if kls_acc else 0.0))
                        update_step += 1

                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        if grad_clip > 0:
                            nn.utils.clip_grad_norm_(list(model.parameters()), grad_clip)
                        opt.step()

                        # TBPTT truncation point after every optimizer step
                        h = h.detach()
                        losses_acc.clear()
                        nlls_acc.clear()
                        kls_acc.clear()

                        if do_window_end:
                            t0 = t + 1
                            weighter.reset()

            # -------------------------------------------------
            # STYLE 3: APPROX (micro-steps + window-end TBPTT replay)
            # -------------------------------------------------
            else:  # style == "approx"
                t0 = 0
                # detached streaming state (used for micro-steps + to seed replay start)
                h_det = model.init_state(batch_size=1, device=device).detach()
                h0_det = h_det.detach()

                buf_x: List[torch.Tensor] = []
                buf_y: List[torch.Tensor] = []
                buf_nll: List[float] = []
                buf_kl: List[float] = []
                # (loss tensors for replay are computed at window end; micro-step uses loss_t directly)

                for t in range(T):
                    x_t = _ensure_BND(x_seq[t : t + 1])
                    y_t = _ensure_BND(y_seq[t : t + 1])

                    # store for window replay
                    buf_x.append(x_t)
                    buf_y.append(y_t)

                    in_window = (t - t0 + 1)
                    do_micro = (in_window % S == 0) and (in_window < W)
                    do_window_end = (in_window == W) or (t == T - 1)

                    # ---- micro-step: short-horizon update at time t (stopgrad on h_{t-1}) ----
                    if do_micro:
                        beta_u = beta_scheduler(update_step)
                        loss_t, stats_t, _ = model.elbo_step(h_det.detach(), x_t, y_t, beta=beta_u, K=K_train)

                        nll_t = float(stats_t.get("nll", 0.0))
                        kl_t = float(stats_t.get("kl", 0.0))

                        logs["nll"] += nll_t
                        logs["kl"] += kl_t
                        logs["loss"] += float(loss_t.item())
                        n += 1

                        if (update_step % print_every == 0):
                            print(
                                f"[{cfg.config_stem}][{train_style} micro] ep={ep}/{cfg.epochs} t={t+1}/{T} upd={update_step} "
                                f"loss={float(loss_t.item()):.4f} nll={nll_t:.4f} kl={kl_t:.4f}"
                            )

                        trace["step"].append(float(update_step))
                        trace["loss"].append(float(loss_t.item()))
                        trace["nll"].append(nll_t)
                        trace["kl"].append(kl_t)
                        update_step += 1

                        opt.zero_grad(set_to_none=True)
                        loss_t.backward()
                        if grad_clip > 0:
                            nn.utils.clip_grad_norm_(list(model.parameters()), grad_clip)
                        opt.step()

                    # ---- advance detached filter state (no grad) under *current* params ----
                    with torch.no_grad():
                        h_det = model.update_state(h_det, x_t, y_t, K=1)

                    # for replay weights (optional: store running stats from the micro forward if you want;
                    # but replay recomputes anyway. we keep these only for diagnostics.)
                    # (If you want: you can fill buf_nll/buf_kl via a no_grad elbo_step, but that doubles compute.)

                    # ---- window end: TBPTT replay over buffered window starting from stored h0_det ----
                    if do_window_end:
                        # replay with grad
                        h_prev = h0_det.detach()
                        losses_u: List[torch.Tensor] = []
                        nlls_u: List[float] = []
                        kls_u: List[float] = []
                        beta_u = beta_scheduler(update_step)

                        for x_u, y_u in zip(buf_x, buf_y):
                            loss_u, stats_u, h_prev = model.elbo_step(h_prev, x_u, y_u, beta=beta_u, K=K_train)
                            losses_u.append(loss_u)
                            nlls_u.append(float(stats_u.get("nll", 0.0)))
                            kls_u.append(float(stats_u.get("kl", 0.0)))

                            logs["nll"] += float(stats_u.get("nll", 0.0))
                            logs["kl"] += float(stats_u.get("kl", 0.0))
                            logs["loss"] += float(loss_u.item())
                            n += 1

                        w = _weights_from_nlls(nlls_u)
                        loss = (w * torch.stack(losses_u, dim=0)).sum()

                        print(
                            f"[{model_name}][{train_style} tbptt] ep={ep}/{cfg.epochs} t={t+1}/{T} upd={update_step} "
                            f"loss={float(loss.item()):.4f} "
                            f"nll={float(np.mean(nlls_u)) if nlls_u else float('nan'):.4f} "
                            f"kl={float(np.mean(kls_u)) if kls_u else float('nan'):.4f}"
                        )

                        trace["step"].append(float(update_step))
                        trace["loss"].append(float(loss.item()))
                        trace["nll"].append(float(np.mean(nlls_u) if nlls_u else 0.0))
                        trace["kl"].append(float(np.mean(kls_u) if kls_u else 0.0))
                        update_step += 1

                        opt.zero_grad(set_to_none=True)
                        loss.backward()
                        if grad_clip > 0:
                            nn.utils.clip_grad_norm_(list(model.parameters()), grad_clip)
                        opt.step()

                        # after window-end update, set filter state to the replay end-state (consistent w/ current params)
                        h_det = h_prev.detach()
                        h0_det = h_det.detach()

                        # reset window
                        buf_x.clear()
                        buf_y.clear()
                        buf_nll.clear()
                        buf_kl.clear()
                        t0 = t + 1
                        weighter.reset()

            # epoch summary
            for k in logs:
                logs[k] /= max(1, n)

            print(f"[{model_name}][ep {ep}][{train_style}] Loss {logs['loss']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")
            last_logs = logs

        # ---------------- save ----------------
        if save_folder:
            save_folder = Path(save_folder)
            save_folder.mkdir(parents=True, exist_ok=True)
            model_path = save_folder / "model.pt"
            # Save meta-data .json
            meta = {
            "experiment": getattr(cfg, "experiment", ""),
            "seed": int(getattr(cfg, "seed", 0)),
            "model_name": model_name,
            "model_key": model_key,
            "training_style": train_style,   # exact/chunk/stride
            "structured": bool(structured),
            "K_train": int(getattr(cfg, "K_train", 1)),
            "K_eval": int(getattr(cfg, "K_eval", getattr(cfg, "K", 1))),
            "T": int(getattr(cfg, "T", 0)),
            "T_eval": int(getattr(cfg, "T_eval", getattr(cfg, "T", 0))),
            "N_t": int(getattr(cfg, "N_t", 1)),
            }
            (save_folder / "run_meta.json").write_text(json.dumps(meta, indent=2))
            # Save loss curve data for diagnostic
            save_update_loss_curve(
                Path(save_folder),
                trace,
                fname_stem="loss_curve_updates",
                title=f"{model_name} per-update diagnostics ({train_style})",
            )
            # Save model.pt
            save_single(
                model_path,
                model,
                opt,
                args=cfg,
                metrics=last_logs,
                epoch=int(getattr(cfg, "epochs", 1)),
                extra={"model_key": model_key, "training_style": train_style, "structured": structured},
            )
            print(f"[{model_name}] Saved model: {model_path}")

        # ---------------- eval ----------------
        test_metrics = self.eval_regression_stateful(model, Path(save_folder) if save_folder else None, eval_cfg=cfg)

        return TrainReturn(
            model=model,
            optimizer=opt,
            logs=last_logs,
            test_metrics=test_metrics,
            ckpt_path=Path(save_folder) if save_folder else None,
        )


if __name__ == "__main__":
    from pathlib import Path

    # ------------------------------------------------------------
    # User edits:
    #   - model_list:
    #       None or []  -> run ALL models found in config dir
    #       ["VRNN", "LT_unstructured", ...] -> run subset by config stem
    #   - config_path: directory that contains common.json + per-model .json files
    #   - auto_gen: if True and configs missing, auto-write them
    # ------------------------------------------------------------
    model_list = ["LT_structured", "LT_unstructured", "VRNN", "DSSM", "MC-DO", "BBB", "DeepEns"] 
    # model_list = ["MC-DO", "DeepEns", "BBB"]

    data_set = "synthetic_e1"

    if data_set == "jena_climate":
        config_path = Path("configs") / "jena_climate"
    elif data_set == "synthetic_e1":
        config_path = Path("configs") / "e1_synthetic"

    auto_gen = True
    save_dir = "results"

    # Init
    trainer = Trainer(
        config_path=config_path,
        model_list=model_list,
        auto_gen=auto_gen,
        save_dir=save_dir,
        data_set=data_set,
    )

    # Train
    ret = trainer.train()



