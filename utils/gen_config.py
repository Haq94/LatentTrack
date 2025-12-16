# utils/gen_config.py
from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Dict, Any, List

from utils.model_builders import build_models_from_cfg
from utils.param_table import compute_param_counts


def generate_e1_synthetic_master() -> Dict[str, Any]:
    """
    Master config = defaults + run list.
    main.py loads this and dispatches.
    """
    defaults: Dict[str, Any] = {
        "experiment": "e1_synthetic",
        "data": {"name": "SyntheticE1", "x_dim": 1},

        "train": {
            "T": 12000,
            "epochs": 1,
            "window": 256,
            "stride": 32,
            "seed": 0,
            "lr": 2e-3,
            "beta": 1.0,
            "K": 20,
            "grad_clip": 1.0,

            # LatentTrack algorithm (used when model == "LT")
            "algo": "exact",  # ["exact","chunk","approx"]

            "weighting": "fixed_recency",   # ["uniform", "fixed_recency", "surprise"]
            "recency_lambda": 1.0,
            "surprise_alpha": 1.0,
            "ema_alpha": 0.9,

        },

        "model": {
            "hidden": 96,
            "state_dim": 32,
            "z_dim": 8,
            "dropout_p": 0.1,

            "dssm_embed_dim": 70,
            "dssm_mlp_dim": 55,

            "vrnn_latent_dim": 24,
            "vrnn_hidden_dim": 128,

            "lt_state_dim": 32,
            "lt_feat_dim": 16,
            "lt_z_dim": 8,
            "lt_K": 1,
            "lt_head_only": False,
            "lt_structured": False,
            "lt_kl_mc": 3,
            "enc_dim": 16,
            "lt_hyper_hidden_dim": 38,

            "hidden_ens": 68,
            "M_ens": 4,

            "hidden_mcdo": 136,

            "hidden_ttt": 96,
            "ttt_steps": 1,
            "ttt_lr": 1e-3,
        },

        "eval": {
            "eval_T": 1000,
            "eval_seed": 1234,
            "eval_K": 20,
        },
    }

    runs: List[Dict[str, Any]] = [
        # LatentTrack: 3 algorithm variants
        {"name": "LT_exact",  "model_name": "LT", "overrides": {"train": {"algo": "exact"}}},
        {"name": "LT_chunk",  "model_name": "LT", "overrides": {"train": {"algo": "chunk"}}},
        {"name": "LT_approx", "model_name": "LT", "overrides": {"train": {"algo": "approx"}}},

        # Baselines
        {"name": "BBB",       "model_name": "BBB",     "overrides": {}},
        {"name": "DSSM",      "model_name": "DSSM",    "overrides": {}},
        {"name": "VRNN",      "model_name": "VRNN",    "overrides": {}},
        {"name": "DeepEns",   "model_name": "DeepEns", "overrides": {}},
        {"name": "MC-DO",     "model_name": "MC-DO",   "overrides": {}},
        {"name": "TTT",       "model_name": "TTT",     "overrides": {}},
    ]

    master = {
        "meta": {
            "generated_by": "utils/gen_config.py",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "version": 1,
        },
        "defaults": defaults,
        "runs": runs,
    }
    return master


def merge_cfg(defaults: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, Any]:
    """
    Deep-ish merge for train/model/eval/data blocks.
    """
    cfg = deepcopy(defaults)
    for section, patch in (overrides or {}).items():
        if section not in cfg or not isinstance(cfg[section], dict):
            cfg[section] = deepcopy(patch)
        else:
            cfg[section].update(patch)
    return cfg


def expand_master_to_run_cfgs(master: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    defaults = master["defaults"]
    out: Dict[str, Dict[str, Any]] = {}
    for r in master["runs"]:
        name = r["name"]
        cfg = merge_cfg(defaults, r.get("overrides", {}))
        cfg["run_name"] = name
        cfg["model_name"] = r["model_name"]

        # convenience: eval_K defaults to train.K
        if cfg.get("eval", {}).get("eval_K", None) is None:
            cfg["eval"]["eval_K"] = cfg["train"]["K"]

        out[name] = cfg
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=str, default="configs/e1_synthetic_master.json")
    p.add_argument("--write_per_run", action="store_true")
    p.add_argument("--per_run_dir", type=str, default="configs/e1_synthetic")
    args = p.parse_args()

    master = generate_e1_synthetic_master()

    # For param counts, build from the DEFAULTS (one consistent set of sizes)
    models = build_models_from_cfg(master["defaults"])
    param_counts = compute_param_counts(models)
    master["param_counts"] = param_counts

    print("Model\tTotalParams\tTestParams")
    for name, row in param_counts.items():
        print(f"{name}\t{row['total_params']}\t{row['test_params']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(master, indent=2))
    print(f"\nSaved MASTER config (+ param table) to {out_path}")

    if args.write_per_run:
        run_cfgs = expand_master_to_run_cfgs(master)
        run_dir = Path(args.per_run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        for run_name, cfg in run_cfgs.items():
            pth = run_dir / f"{run_name}.json"
            pth.write_text(json.dumps(cfg, indent=2))
        print(f"Saved {len(run_cfgs)} per-run configs to {run_dir}")


if __name__ == "__main__":
    main()
