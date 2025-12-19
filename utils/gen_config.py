# utils/gen_config.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Any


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
        "experiment": "e1_synthetic",
        "data": {
            "name": "SyntheticE1",
            "N_t": 16,
            "x_dim": 1,
            "y_dim": 1,
        },
        "train": {
            "T": 12000,
            "epochs": 1,
            "window": 256,
            "stride": 32,
            "seed": 0,
            "lr": 2e-3,
            "beta": 1.0,
            "grad_clip": 1.0,

            # If you’re using window weighting across baselines/LT
            "weighting": "fixed_recency",  # ["uniform", "fixed_recency", "surprise"]
            "recency_lambda": 1.0,
            "surprise_alpha": 1.0,
            "ema_alpha": 0.9,

            # MC controls (optional but recommended)
            # (You can ignore in models that don't use it.)
            "K_train": 1,
        },
        "eval": {
            "T_eval": 1000,
            "seed_eval": 1234,
            "K_eval": 20,
        },
    }


# ---------------- Model-specific configs ---------------- #

def make_bbb() -> Dict[str, Any]:
    return {
        "model_name": "BBB",
        "hidden": 96,
    }


def make_dssm() -> Dict[str, Any]:
    return {
        "model_name": "DSSM",
        "state_dim": 32,
        "z_dim": 8,
        "dssm_embed_dim": 70,
        "dssm_mlp_dim": 55,
    }


def make_vrnn() -> Dict[str, Any]:
    return {
        "model_name": "VRNN",
        "state_dim": 32,
        "z_dim": 8,
        "vrnn_latent_dim": 24,
        "vrnn_hidden_dim": 128,
    }

def make_deep_ens() -> Dict[str, Any]:
    return {
        "model_name": "DeepEns",
        "hidden_ens": 68,
        "M_ens": 4,
    }

def make_mcdo() -> Dict[str, Any]:
    return {
        "model_name": "MC-DO",
        "hidden_mcdo": 136,
        "dropout_p": 0.1,
    }



def make_ttt() -> Dict[str, Any]:
    return {
        "model_name": "TTT",
        # equalized
        "hidden_ttt": 96,
        "ttt_steps": 1,
        "ttt_lr": 1e-3,
    }


def make_lt_unstructured() -> Dict[str, Any]:
    return {
        "model_name": "LT",
        # Only exact for LT (per your decision)
        "algo": "exact",
        "structured": False,

        # equalized LT-specific sizes
        "enc_dim": 16,
        "lt_state_dim": 32,
        "lt_feat_dim": 16,
        "lt_z_dim": 8,
        "lt_K": 1,
        "lt_head_only": False,
        "lt_hyper_hidden_dim": 38,

        # still include so code path is explicit, even if unused
        "lt_kl_mc": 3,
    }


def make_lt_structured() -> Dict[str, Any]:
    cfg = make_lt_unstructured()
    cfg["structured"] = True
    return cfg


def main():
    p = argparse.ArgumentParser(description="Generate simple per-model JSON configs + common.json.")
    p.add_argument(
        "--out_dir",
        type=str,
        default="configs/e1_synthetic",
        help="Directory to write common.json and per-model json files.",
    )
    args = p.parse_args()
    out_dir = Path(args.out_dir)

    # common.json
    _write_json(out_dir / "common.json", make_common())

    # per-model
    _write_json(out_dir / "BBB.json", make_bbb())
    _write_json(out_dir / "DSSM.json", make_dssm())
    _write_json(out_dir / "VRNN.json", make_vrnn())
    _write_json(out_dir / "DeepEns.json", make_deep_ens())
    _write_json(out_dir / "MC-DO.json", make_mcdo())
    _write_json(out_dir / "TTT.json", make_ttt())

    # LT variants
    _write_json(out_dir / "LT_unstructured.json", make_lt_unstructured())
    _write_json(out_dir / "LT_structured.json", make_lt_structured())


if __name__ == "__main__":
    # 1) Generate jsons as usual
    main()

    # 2) Build models + count params + write param_counts.json next to the configs
    import time
    from utils.model_builders import build_model_from_cfg
    from utils.param_counter import count_parameters, count_test_parameters

    # Re-parse out_dir the same way main() does (simple + robust)
    p = argparse.ArgumentParser(description="Generate configs + param_counts.json")
    p.add_argument("--out_dir", type=str, default="configs/e1_synthetic")
    args = p.parse_args()
    out_dir = Path(args.out_dir)

    # Load the JSONs we just wrote
    common_cfg = json.loads((out_dir / "common.json").read_text())

    # Exclude rules for "test-time parameters"
    # (These match your param_counter docstrings.)
    exclude_map = {
        "LT": ["posterior"],      # exclude q / posterior nets
        "DSSM": ["post_net"],     # exclude q-net
        # "VRNN": ["enc"],          # exclude encoder (inference network)
    }

    # Iterate all model json files (skip common.json)
    rows: Dict[str, Dict[str, Any]] = {}

    model_paths = sorted([p for p in out_dir.glob("*.json") if (p.name != "common.json" and p.name != "param_counts.json")])
    for mp in model_paths:
        model_cfg = json.loads(mp.read_text())

        model = build_model_from_cfg(model_cfg)

        model_name = str(model_cfg.get("model_name", "<?>"))
        exclude = exclude_map.get(model_name, [])

        total_params = int(count_parameters(model, trainable_only=True))
        test_params = int(count_test_parameters(model, exclude_substrings=exclude, trainable_only=True))

        rows[mp.stem] = {
            "model_name": model_name,
            "total_params": total_params,
            "test_params": test_params,
            "exclude_substrings": exclude,
        }

    # Print table
    print(f"\n{'Config':16s} {'Model':10s} {'Total':>10s} {'Test':>10s}")
    for k in sorted(rows.keys()):
        r = rows[k]
        print(f"{k:16s} {r['model_name']:10s} {r['total_params']:10d} {r['test_params']:10d}")

    # Save param_counts.json next to the configs
    out_obj = {
        "meta": {
            "generated_by": "utils/gen_config.py",
            "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "param_counts": rows,
    }
    _write_json(out_dir / "param_counts.json", out_obj)


