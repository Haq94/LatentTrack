# utils/gen_config_jena_climate.py
from __future__ import annotations

import torch
import argparse
import json
import time
from pathlib import Path
from typing import Dict, Any
import numpy as np

def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    print(f"[gen_config] wrote {path}")


def make_common() -> Dict[str, Any]:
    """
    Common settings shared across all runs.
    NO model hyperparameters in here.
    """
    return {
        "experiment": "jena_climate",
        "data": {
            "name": "JenaClimate",
            "N_t": 1,
            "x_dim": 13,
            "y_dim": 1,
            "double": False,
        },
        "train": {
            "split_frac": 0.7,
            "horizon": 6,
            "downsample": 6,
            "T": np.inf,             # Maximum number of samples used for training (only used for smoke test, set to np.inf)
            "epochs": 6,        # 6
            "window_static": 256,      # 256
            "stride_static": 32,       # 32
            "window_state": 256,       # 256
            "stride_state": np.nan, # Only applicable for "exact" or "approx", put nan as a placeholder for "chunk"
            "seeds": [100*n for n in range(25)],
            "lr": 1e-4,
            "grad_clip": 1.0,

            # Beta scheduler
            "beta_scheduler": "linear",
            "beta_max": 1.0,
            "beta_warmup_update_static": 4600,      # roughly 3 epochs for a stride_static of 32
            "beta_warmup_update_state": 575,        # Roughly 3 epochs for "chunk" with a window_state of 256
            "beta_sigmoid_k": 10,
            "beta_min": 0.0,

            # If you’re using window weighting across baselines/LT
            "weighting": "fixed_recency",  # ["uniform", "fixed_recency", "surprise"]
            "recency_lambda": 0.9,
            "surprise_alpha": 0.8,
            "ema_alpha": 0.75,

            # MC controls (optional)
            "K_train": 1,

            # Train type ["exact", "chunk", "approx"]
            "train_style": "chunk",

            # Print every
            "print_every": 100,     # 50/ 100

            # Record stats every
            "stats_every": 25,      # 25/ 50

            # Turn timer on
            "enable_timing": True,

            # AMP optimization
            "use_amp": True,
            "amp_dtype": "bf16",        # bf16 or fp16 

            # Compile optimization
            "use_compile": True,
            "compile_mode": "reduce-overhead",       # "reduce-overhead" or "max-autotune"
            "compile_dynamic": True,
            "compile_fullgraph": False,
            "compile_backend": "inductor",
        },
        "eval": {
            "horizon": 6,
            "downsample": 6,
            "T_eval": np.inf,         # Maximum number of samples used for eval (only used for smoke test set to np.inf for full run)
            "batch_size_eval": 200,   # Only used for static models
            "seed_eval": 1234,
            "K_eval": 100,
        },
    }


# ---------------- Model-Configs: Synthetic E1 ---------------- #

def make_bbb() -> Dict[str, Any]:
    return {
        "model_name": "BBB",
        "hidden": 92,
    }


def make_dssm() -> Dict[str, Any]:
    return {
        "model_name": "DSSM",
        "state_dim": 64,
        "z_dim": 8,
        "embed_dim": 20,
        "mlp_dim": 20,
        "post_hidden_dim": 16,
    }


def make_vrnn() -> Dict[str, Any]:
    return {
        "model_name": "VRNN",
        "state_dim": 64,
        "z_dim": 8,
        "latent_dim": 12,
        "hidden_dim": 12,
    }


def make_deep_ens() -> Dict[str, Any]:
    return {
        "model_name": "DeepEns",
        "hidden": 36,
        "M": 10,
    }


def make_mcdo() -> Dict[str, Any]:
    return {
        "model_name": "MC-DO",
        "hidden": 130,
        "dropout_p": 0.1,
    }


def make_lt_unstructured() -> Dict[str, Any]:
    return {
        "model_name": "LT",
        "structured": False,

        "enc_dim": 11,
        "state_dim": 64,     # 64
        "pred_hidden": 10,
        "z_dim": 8,         # 8

        "lt_head_only": False,
        "hyper_hidden_dim": 15,     # 15
    }


def make_lt_structured() -> Dict[str, Any]:
    return {
        "model_name": "LT",
        "structured": True,

        "enc_dim": 9,
        "state_dim": 64,    # 64
        "pred_hidden": 9,
        "z_dim": 8,         # 8

        "lt_head_only": False,
        "hyper_hidden_dim": 14,     # 14

        "kl_mc": 1,
    }

def create_jena_climate_config_json(out_dir: str = "configs/e1_synthetic") -> Path:
    """
    Python-callable config writer. NO argparse here.
    Returns the config directory Path.
    """
    out_dir_p = Path(out_dir)

    _write_json(out_dir_p / "common.json", make_common())

    _write_json(out_dir_p / "BBB.json", make_bbb())
    _write_json(out_dir_p / "DSSM.json", make_dssm())
    _write_json(out_dir_p / "VRNN.json", make_vrnn())
    _write_json(out_dir_p / "DeepEns.json", make_deep_ens())
    _write_json(out_dir_p / "MC-DO.json", make_mcdo())
    _write_json(out_dir_p / "LT_unstructured.json", make_lt_unstructured())
    _write_json(out_dir_p / "LT_structured.json", make_lt_structured())

    return out_dir_p


if __name__ == "__main__":
    """
    Script usage:
        python utils/gen_config.py --out_dir configs/e1_synthetic

    What it does:
        1) Generates and writes:
            - common.json
            - BBB.json, DSSM.json, VRNN.json, DeepEns.json, MC-DO.json
            - LT_unstructured.json, LT_structured.json
        2) Builds each model from the written configs and prints:
            - TOTAL trainable parameters
            - TEST-TIME trainable parameters (with LT-specific exclusions)
    """

    from pathlib import Path

    from utils.config_loader import load_common, load_all_models
    from utils.model_builders import build_model_from_cfg
    from utils.param_counter import count_parameters, count_test_parameters

    # ---------------- CLI ----------------
    p = argparse.ArgumentParser(description="Generate per-model JSON configs + common.json, then print param counts.")
    p.add_argument(
        "--out_dir",
        type=str,
        default="configs/jena_climate",
        help="Directory to write common.json and per-model json files.",
    )
    args = p.parse_args()
    out_dir = Path(args.out_dir)

    # ---------------- 1) write configs ----------------
    _write_json(out_dir / "common.json", make_common())

    _write_json(out_dir / "BBB.json", make_bbb())
    _write_json(out_dir / "DSSM.json", make_dssm())
    _write_json(out_dir / "VRNN.json", make_vrnn())
    _write_json(out_dir / "DeepEns.json", make_deep_ens())
    _write_json(out_dir / "MC-DO.json", make_mcdo())
    _write_json(out_dir / "LT_unstructured.json", make_lt_unstructured())
    _write_json(out_dir / "LT_structured.json", make_lt_structured())

    # ---------------- 2) count params from written configs ----------------
    common_cfg = load_common(out_dir / "common.json")
    model_cfgs = load_all_models(out_dir)

    def get_exclude_substrings(run_cfg: dict) -> list[str]:
        """
        Substrings of parameter names to EXCLUDE from TEST-TIME param counts,
        consistent with your current LatentTrack.predict() usage:

          - LT unstructured: exclude posterior + transition (transition doesn't exist; harmless)
          - LT structured  : exclude prior (prior doesn't exist; harmless)
        """
        model_name = str(run_cfg.get("model_name", ""))
        if model_name == "LT":
            structured = bool(run_cfg.get("structured", False))
            return ["prior"] if structured else ["posterior", "transition"]
        if model_name == "DSSM":
            return ["post_net"]
        return []

    print("\n================ PARAMETER COUNT SUMMARY ================\n")
    print(f"Config dir: {out_dir}\n")

    # Collect rows for a compact table
    rows = []

    for stem, mcfg in model_cfgs.items():
        mcfg["x_dim"] = common_cfg["data"]["x_dim"]
        mcfg["y_dim"] = common_cfg["data"]["y_dim"]

        model_name = mcfg["model_name"]
        structured = bool(mcfg.get("structured", False))

        model = build_model_from_cfg(mcfg)

        total_params = count_parameters(model)
        exclude = get_exclude_substrings(mcfg)
        test_params = count_test_parameters(model, exclude_substrings=exclude)

        # Pretty model label (one line)
        label = stem
        if model_name == "LT":
            label = "LT_structured" if structured else "LT_unstructured"

        rows.append((label, total_params, test_params))

    # Sort rows by name for stable output
    rows.sort(key=lambda x: x[0])

    # Compute column widths
    name_w = max(len("Model"), max(len(r[0]) for r in rows))
    tot_w  = max(len("TotalParams"), max(len(f"{r[1]:,}") for r in rows))
    tst_w  = max(len("TestParams"),  max(len(f"{r[2]:,}") for r in rows))

    # Header
    print(f"{'Model':<{name_w}}  {'TotalParams':>{tot_w}}  {'TestParams':>{tst_w}}")
    print(f"{'-'*name_w}  {'-'*tot_w}  {'-'*tst_w}")

    # Rows
    for name, tot, tst in rows:
        print(f"{name:<{name_w}}  {tot:>{tot_w},}  {tst:>{tst_w},}")

    print("")

