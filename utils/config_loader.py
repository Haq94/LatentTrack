# utils/config_loader.py
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def load_json(path: str | Path) -> Dict[str, Any]:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Config file not found: {p}")
    with p.open("r") as f:
        obj = json.load(f)
    if not isinstance(obj, dict):
        raise ValueError(f"Config must be a JSON object (dict). Got: {type(obj)}")
    return obj


def load_common(common_path: str | Path) -> Dict[str, Any]:
    """Load common.json (data/train/eval only)."""
    return load_json(common_path)


def load_model(model_path: str | Path) -> Dict[str, Any]:
    """Load a per-model architecture config."""
    cfg = load_json(model_path)
    if "model_name" not in cfg:
        raise ValueError(f"Model config missing required key 'model_name': {model_path}")
    return cfg


def load_all_models(cfg_dir: str | Path) -> Dict[str, Dict[str, Any]]:
    """
    Load all *model* configs in a directory.

    Important: skip non-model JSON files like:
      - common.json
      - param_counts.json
      - anything without 'model_name'
    """
    d = Path(cfg_dir)
    if not d.exists():
        raise FileNotFoundError(f"Config directory not found: {d}")

    skip_names = {"common.json", "param_counts.json", "param_count.json"}
    out: Dict[str, Dict[str, Any]] = {}

    for p in sorted(d.glob("*.json")):
        if p.name in skip_names:
            continue

        cfg = load_json(p)
        # Only treat it as a model config if it has model_name
        if isinstance(cfg, dict) and "model_name" in cfg:
            out[p.stem] = cfg

    return out


if __name__ == "__main__":
    cfg_dir = Path("configs") / "e1_synthetic"

    common = load_common(cfg_dir / "common.json")
    models = load_all_models(cfg_dir)

    print(f"[config_loader] loaded common.json keys: {sorted(common.keys())}")
    print(f"[config_loader] loaded {len(models)} model configs from {cfg_dir}:")
    for name in sorted(models.keys()):
        print(f"  - {name}: model_name={models[name].get('model_name', '<?>')}")

