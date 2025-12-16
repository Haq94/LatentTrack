# main.py
from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from training.train_latenttrack import train_latenttrack
from training.train_baselines import (
    train_bbb, train_dssm, train_vrnn,
    train_deep_ensemble, train_mc_dropout, train_ttt
)


# -----------------------------
# F5 knobs (edit these)
# -----------------------------
SECTION = "e1"                  # "all" | "e1" | "real" | "ablation"
MASTER_CFG = "configs/e1_synthetic_master.json"
RUNS = "all"                    # "all" or "LT_exact,BBB,VRNN"
SAVE = False
SAVE_ROOT = "runs/main"         # used only if SAVE=True


# -----------------------------
# helpers
# -----------------------------
def load_master(path: str) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Missing master config: {p}")
    return json.loads(p.read_text())


def deep_copy(x: Any) -> Any:
    return json.loads(json.dumps(x))


def merge(a: Dict[str, Any], b: Dict[str, Any]) -> Dict[str, Any]:
    """Deep merge b into a (b wins)."""
    out = deep_copy(a)
    for k, v in b.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = merge(out[k], v)
        else:
            out[k] = deep_copy(v)
    return out


def to_args(cfg: Dict[str, Any]) -> Namespace:
    # flatten defaults: train/eval/model into a single Namespace
    flat: Dict[str, Any] = {}
    for k, v in cfg.items():
        if not isinstance(v, dict):
            flat[k] = v
    for sec in ("train", "eval", "model", "data"):
        if isinstance(cfg.get(sec), dict):
            flat.update(cfg[sec])
    return Namespace(**flat)


def normalize_common(args: Namespace) -> None:
    if getattr(args, "device", None) is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    # common eval fallback
    if getattr(args, "eval_K", None) is None and getattr(args, "K", None) is not None:
        args.eval_K = int(args.K)

    # LT weighting defaults (prevents your current crash)
    if getattr(args, "weighting", None) is None:
        args.weighting = "fixed_recency"
    if getattr(args, "recency_lambda", None) is None:
        args.recency_lambda = 1.0
    if getattr(args, "surprise_alpha", None) is None:
        args.surprise_alpha = 1.0
    if getattr(args, "ema_alpha", None) is None:
        args.ema_alpha = 0.9


def normalize_lt(args: Namespace) -> None:
    normalize_common(args)

    # window/stride -> W/S
    if getattr(args, "W", None) is None:
        args.W = int(getattr(args, "window"))
    if getattr(args, "S", None) is None:
        args.S = int(getattr(args, "stride"))

    # lt_K -> K
    if getattr(args, "K", None) is None and getattr(args, "lt_K", None) is not None:
        args.K = int(args.lt_K)

    # lt_structured/lt_kl_mc -> structured/kl_mc
    if getattr(args, "structured", None) is None and getattr(args, "lt_structured", None) is not None:
        args.structured = bool(args.lt_structured)
    if getattr(args, "kl_mc", None) is None and getattr(args, "lt_kl_mc", None) is not None:
        args.kl_mc = int(args.lt_kl_mc)

    # lt_hyper_hidden_dim -> lt_hidden_dim
    if getattr(args, "lt_hidden_dim", None) is None and getattr(args, "lt_hyper_hidden_dim", None) is not None:
        args.lt_hidden_dim = int(args.lt_hyper_hidden_dim)

    if getattr(args, "algo", None) is None:
        args.algo = "exact"

    if getattr(args, "eval_K", None) is None:
        args.eval_K = int(args.K)


def normalize_baseline(args: Namespace, model_name: str) -> None:
    normalize_common(args)

    # enforce model-specific equalized sizes
    if model_name == "DeepEns":
        if getattr(args, "hidden_ens", None) is not None:
            args.hidden = int(args.hidden_ens)
        if getattr(args, "M_ens", None) is not None:
            args.M = int(args.M_ens)

    elif model_name == "MC-DO":
        if getattr(args, "hidden_mcdo", None) is not None:
            args.hidden = int(args.hidden_mcdo)

    elif model_name == "TTT":
        if getattr(args, "hidden_ttt", None) is not None:
            args.hidden = int(args.hidden_ttt)

    elif model_name == "VRNN":
        if getattr(args, "vrnn_hidden_dim", None) is not None:
            args.state_dim = int(args.vrnn_hidden_dim)
        if getattr(args, "vrnn_latent_dim", None) is not None:
            args.z_dim = int(args.vrnn_latent_dim)

    # minimal sanity
    if getattr(args, "eval_K", None) is None:
        args.eval_K = int(args.K)


def run_one(run_cfg: Dict[str, Any]) -> None:
    args = to_args(run_cfg)
    model_name = getattr(args, "model_name", None)
    run_name = getattr(args, "run_name", model_name or "run")

    # optional saving
    if SAVE:
        args.save = True
        args.save_dir = str(Path(SAVE_ROOT) / run_name)
    elif getattr(args, "save", None) is None:
        args.save = False

    # seed
    if getattr(args, "seed", None) is not None:
        torch.manual_seed(int(args.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed))

    print(f"\n=== {run_name} ({model_name}) ===")

    if model_name and model_name.startswith("LT"):
        normalize_lt(args)
        print(f"[LT] algo={args.algo} T={args.T} ep={args.epochs} W={args.W} S={args.S} K={args.K} eval_K={args.eval_K}")
        train_latenttrack(args)
        return

    if model_name is None:
        raise ValueError("Run is missing model_name.")

    normalize_baseline(args, model_name)
    print(f"[BL] T={args.T} ep={args.epochs} window={args.window} stride={args.stride} K={args.K} eval_K={args.eval_K}")

    if model_name == "BBB":
        train_bbb(args)
    elif model_name == "DSSM":
        train_dssm(args)
    elif model_name == "VRNN":
        train_vrnn(args)
    elif model_name == "DeepEns":
        train_deep_ensemble(args)
    elif model_name == "MC-DO":
        train_mc_dropout(args)
    elif model_name == "TTT":
        train_ttt(args)
    else:
        raise ValueError(f"Unknown model_name: {model_name}")


# -----------------------------
# sections
# -----------------------------
def run_e1(master: Dict[str, Any]) -> None:
    defaults = master.get("defaults", {})
    runs = master.get("runs", [])

    # pick runs
    want: Optional[List[str]]
    if RUNS.strip().lower() == "all":
        want = None
    else:
        want = [x.strip() for x in RUNS.split(",") if x.strip()]

    for r in runs:
        run_name = r.get("run_name", "")
        if want is not None and run_name not in want:
            continue
        cfg = merge(defaults, r)
        run_one(cfg)


def run_real(_master: Dict[str, Any]) -> None:
    print("Real-data section not implemented yet (add calls here).")


def run_ablation(master: Dict[str, Any]) -> None:
    print("Ablation section placeholder.")
    # Example: run LT_exact with structured on/off
    defaults = master.get("defaults", {})
    runs = {r["run_name"]: r for r in master.get("runs", [])}
    base = runs.get("LT_exact", None)
    if base is None:
        print("No LT_exact in runs; skipping ablation.")
        return

    for structured in (False, True):
        cfg = merge(defaults, base)
        cfg = deep_copy(cfg)
        cfg.setdefault("model", {})
        cfg["model"]["lt_structured"] = structured
        cfg["run_name"] = f"ABL_LT_exact_struct{int(structured)}"
        run_one(cfg)


# -----------------------------
# entry
# -----------------------------
if __name__ == "__main__":
    master = load_master(MASTER_CFG)

    if SECTION == "all":
        run_e1(master)
        run_real(master)
        run_ablation(master)
    elif SECTION == "e1":
        run_e1(master)
    elif SECTION == "real":
        run_real(master)
    elif SECTION == "ablation":
        run_ablation(master)
    else:
        raise ValueError(f"Unknown SECTION={SECTION}")

