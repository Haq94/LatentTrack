# main.py
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Optional

from utils import gen_config
from utils.config_loader import load_common, load_all_models
from utils.model_builders import build_model_from_cfg
from training.trainer import Trainer


# ----------------------------- small helpers -----------------------------

def _write_json(path: Path, obj: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2))
    print(f"[main] wrote {path}")


def generate_configs(cfg_dir: Path) -> None:
    """Programmatically run the logic in utils/gen_config.py (no subprocess needed)."""
    cfg_dir.mkdir(parents=True, exist_ok=True)

    _write_json(cfg_dir / "common.json", gen_config.make_common())

    _write_json(cfg_dir / "BBB.json", gen_config.make_bbb())
    _write_json(cfg_dir / "DSSM.json", gen_config.make_dssm())
    _write_json(cfg_dir / "VRNN.json", gen_config.make_vrnn())
    _write_json(cfg_dir / "DeepEns.json", gen_config.make_deep_ens())
    _write_json(cfg_dir / "MC-DO.json", gen_config.make_mcdo())
    _write_json(cfg_dir / "TTT.json", gen_config.make_ttt())

    _write_json(cfg_dir / "LT_unstructured.json", gen_config.make_lt_unstructured())
    _write_json(cfg_dir / "LT_structured.json", gen_config.make_lt_structured())


def merge_run_cfg(common_cfg: Dict[str, Any], model_cfg: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge common + model cfg into a single dict.
    Keep nested blocks (data/train/eval) intact (Trainer will flatten them via your new init code),
    but also include them for model_builders (it reads cfg["data"]["x_dim"], etc.).
    """
    out = dict(common_cfg)
    out.update(model_cfg)
    return out


def parse_models_arg(models_arg: str, available: List[str]) -> List[str]:
    """
    models_arg:
      - "all"
      - comma-separated list: "BBB,DSSM,LT_structured"
    available are stems from load_all_models(): e.g. ["BBB", "DSSM", "LT_structured", ...]
    """
    if models_arg.strip().lower() == "all":
        return list(available)

    want = [m.strip() for m in models_arg.split(",") if m.strip()]
    # allow case-insensitive matching against available stems
    avail_map = {a.lower(): a for a in available}
    chosen: List[str] = []
    for w in want:
        key = w.lower()
        if key not in avail_map:
            raise ValueError(f"Unknown model '{w}'. Available: {sorted(available)}")
        chosen.append(avail_map[key])
    return chosen


# ----------------------------- main entrypoint -----------------------------

def main():
    p = argparse.ArgumentParser("LatentTrack runner (gen configs -> load -> build -> train)")
    p.add_argument("--cfg_dir", type=str, default="configs/e1_synthetic",
                   help="Directory containing common.json + per-model jsons.")
    p.add_argument("--gen", action="store_true",
                   help="Regenerate configs into cfg_dir using utils/gen_config.py logic.")
    p.add_argument("--models", type=str, default="all",
                   help='Which models to run: "all" or comma list like "BBB,DSSM,LT_structured".')
    p.add_argument("--device", type=str, default=None,
                   help='Override device: "cpu", "cuda", "cuda:0", etc. If None, Trainer default logic applies.')
    p.add_argument("--save_path", type=str, default="results",
                   help="Root save directory. Trainer will create experiment/seed/model subfolders.")
    p.add_argument("--run_name", type=str, default="",
                   help="Optional run_name suffix for Trainer run dirs.")
    args = p.parse_args()

    cfg_dir = Path(args.cfg_dir)

    # 1) Generate configs (optional)
    if args.gen:
        print(f"[main] Generating configs into {cfg_dir} ...")
        generate_configs(cfg_dir)

    # 2) Load configs
    common_path = cfg_dir / "common.json"
    if not common_path.exists():
        raise FileNotFoundError(
            f"Missing {common_path}. Run with --gen once, or point --cfg_dir at an existing config directory."
        )

    common_cfg = load_common(common_path)
    models_cfg = load_all_models(cfg_dir)  # dict: stem -> cfg

    available = sorted(models_cfg.keys())
    chosen = parse_models_arg(args.models, available)
    print(f"[main] Found {len(available)} model configs; running: {chosen}")

    # 3) Run selected models
    for stem in chosen:
        model_cfg = models_cfg[stem]
        run_cfg = merge_run_cfg(common_cfg, model_cfg)

        # Upstream-only overrides that Trainer expects at top-level
        run_cfg["save_path"] = args.save_path
        if args.device is not None:
            run_cfg["device"] = args.device
        if args.run_name:
            run_cfg["run_name"] = args.run_name

        # (Optional) Build the model from cfg to ensure config is self-consistent.
        # Training code in Trainer still instantiates its own internal model,
        # but this catches config/key issues immediately and keeps parity with param_counts tooling.
        try:
            _ = build_model_from_cfg(run_cfg)
        except Exception as e:
            raise RuntimeError(f"build_model_from_cfg failed for '{stem}' with cfg keys={sorted(run_cfg.keys())}") from e

        print("\n" + "=" * 80)
        print(f"[main] TRAIN: {stem}  (model_name={model_cfg.get('model_name')})")
        print("=" * 80)

        trainer = Trainer(SimpleNamespace(**run_cfg))
        out = trainer.train()

        print("\n[main] DONE:", stem)
        print("  logs:", out.logs)
        print("  test:", out.test_metrics)
        print("  ckpt:", out.ckpt_path)

    print("\n[main] All requested runs completed.")


if __name__ == "__main__":
    main()
