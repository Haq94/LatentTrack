# utils/gen_config_e1_synthetic.py
from __future__ import annotations

import argparse
import json
import time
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
        "experiment": "e1_synthetic_12_25_2025",
        "data": {
            "name": "SyntheticE1",
            "N_t": 8,
            "x_dim": 1,
            "y_dim": 1,
        },
        "train": {
            "T": 12000,             # 12000 samples
            "epochs": 10,
            "window": 256,      # 256
            "stride": 32,       # 32
            "seed": 0,
            "lr": 2e-3,
            "grad_clip": 1.0,

            # Beta scheduler
            "beta_scheduler": "linear",
            "beta_max": 1.0,
            "beta_warmup_update": 200,

            # If you’re using window weighting across baselines/LT
            "weighting": "fixed_recency",  # ["uniform", "fixed_recency", "surprise"]
            "recency_lambda": 0.9,
            "surprise_alpha": 0.8,
            "ema_alpha": 0.75,

            # MC controls (optional)
            "K_train": 10,

            # Train type ["exact", "chunk", "approx"]
            "train_style": "chunk",

            # Print every
            "print_every": 10,
        },
        "eval": {
            "T_eval": 12000,         # 1000 samples
            "seed_eval": 1234,
            "K_eval": 100,
        },
    }


# ---------------- Model-specific configs (NO prefixes) ---------------- #

def make_bbb() -> Dict[str, Any]:
    return {
        "model_name": "BBB",
        "hidden": 42,
    }


def make_dssm() -> Dict[str, Any]:
    return {
        "model_name": "DSSM",
        "state_dim": 2,
        "z_dim": 8,
        "embed_dim": 50,
        "mlp_dim": 40,
        "post_hidden_dim": 8,
    }


def make_vrnn() -> Dict[str, Any]:
    return {
        "model_name": "VRNN",
        "state_dim": 2,
        "z_dim": 8,
        "latent_dim": 50,
        "hidden_dim": 50,
    }


def make_deep_ens() -> Dict[str, Any]:
    return {
        "model_name": "DeepEns",
        "hidden": 18,
        "M": 10,
    }


def make_mcdo() -> Dict[str, Any]:
    return {
        "model_name": "MC-DO",
        "hidden": 60,
        "dropout_p": 0.1,
    }


def make_lt_unstructured() -> Dict[str, Any]:
    return {
        "model_name": "LT",
        "structured": False,

        "enc_dim": 10,
        "state_dim": 2,
        "pred_hidden": 10,
        "z_dim": 8,

        "lt_head_only": False,
        "hyper_hidden_dim": 20,
    }


def make_lt_structured() -> Dict[str, Any]:
    return {
        "model_name": "LT",
        "structured": True,

        "enc_dim": 10,
        "state_dim": 2,
        "pred_hidden": 10,
        "z_dim": 8,

        "lt_head_only": False,
        "hyper_hidden_dim": 19,

        "kl_mc": 10,
    }


def main():
    p = argparse.ArgumentParser(description="Generate per-model JSON configs + common.json.")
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
    _write_json(out_dir / "LT_unstructured.json", make_lt_unstructured())
    _write_json(out_dir / "LT_structured.json", make_lt_structured())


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
        default="configs/e1_synthetic",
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
        run_cfg = dict(common_cfg)
        run_cfg.update(mcfg)

        model_name = run_cfg.get("model_name", "<unknown>")
        structured = bool(run_cfg.get("structured", False))

        model = build_model_from_cfg(run_cfg)

        total_params = count_parameters(model)
        exclude = get_exclude_substrings(run_cfg)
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

