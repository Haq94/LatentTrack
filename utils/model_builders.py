# utils/model_builders.py
from __future__ import annotations

from typing import Dict, Any
import torch.nn as nn

from models.latenttrack import LatentTrack
from models.predictor_template import predictor_template
from models.baselines.dssm import DSSM
from models.baselines.vrnn import VRNN
from models.baselines.bbb import BBBMLP
from models.baselines.deep_ensemble import DeepEnsemble
from models.baselines.mc_dropout import MCDropoutNet
from models.baselines.mlp import MLP


def _get_x_dim(cfg: Dict[str, Any]) -> int:
    # support both nested common.json ("data": {"x_dim": ...}) and flattened run cfgs ("x_dim": ...)
    if "x_dim" in cfg:
        return int(cfg["x_dim"])
    return int(cfg.get("data", {}).get("x_dim", 1))


def _get_y_dim(cfg: Dict[str, Any]) -> int:
    if "y_dim" in cfg:
        return int(cfg["y_dim"])
    return int(cfg.get("data", {}).get("y_dim", 1))


def _mcdo_base(x_dim: int, hidden_dim: int, dropout_p: float, y_dim: int) -> nn.Module:
    return MLP(in_dim=x_dim, hidden=hidden_dim, out_dim=2 * y_dim, dropout_p=dropout_p)


# -------------------- Builders: individual models -------------------- #

def _build_lt(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    structured = bool(cfg.get("structured", False))

    enc_dim = int(cfg["enc_dim"])
    state_dim = int(cfg["state_dim"])
    pred_hidden = int(cfg["pred_hidden"])
    z_dim = int(cfg["z_dim"])
    K = int(cfg.get("K", cfg.get("K_train", 1)))
    hyper_hidden_dim = int(cfg["hyper_hidden_dim"])
    head_only = bool(cfg.get("lt_head_only", False))
    kl_mc = int(cfg.get("kl_mc", 1)) if structured else None

    predictor = predictor_template(x_dim=x_dim, y_dim=y_dim, hidden_dim=pred_hidden)

    return LatentTrack(
        h_dim=state_dim,
        x_dim=x_dim,
        y_dim=y_dim,
        z_dim=z_dim,
        K=K,
        hyper_hidden_dim=hyper_hidden_dim,
        enc_dim=enc_dim,
        predictor=predictor,
        lt_head_only=head_only,
        structured=structured,
        kl_mc=kl_mc,
    )


def _build_dssm(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    return DSSM(
        x_dim=x_dim,
        y_dim=y_dim,
        h_dim=int(cfg["state_dim"]),
        z_dim=int(cfg["z_dim"]),
        e_dim=int(cfg["embed_dim"]),
        hidden_dim=int(cfg["mlp_dim"]),
    )


def _build_vrnn(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    return VRNN(
        x_dim=x_dim,
        y_dim=y_dim,
        h_dim=int(cfg["state_dim"]),
        z_dim=int(cfg["z_dim"]),
        latent_dim=int(cfg["latent_dim"]),
        hidden_dim=int(cfg["hidden_dim"]),
    )


def _build_bbb(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)
    return BBBMLP(in_dim=x_dim, hidden=int(cfg["hidden"]), out_dim=y_dim)


def _ens_base(in_dim: int, hidden: int, y_dim: int) -> nn.Module:
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, hidden),
        nn.ReLU(),
        nn.Linear(hidden, 2 * y_dim),
    )


def _build_deep_ens(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    hidden = int(cfg["hidden"])
    M = int(cfg["M"])

    def ctor():
        return _ens_base(x_dim, hidden, y_dim)

    return DeepEnsemble(ctor, M=M)


def _build_mcdo(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    hidden = int(cfg["hidden"])
    dropout_p = float(cfg["dropout_p"])
    base = _mcdo_base(x_dim, hidden, dropout_p, y_dim)
    return MCDropoutNet(base, p=dropout_p)


# -------------------- Public API -------------------- #

def build_model_from_cfg(cfg: Dict[str, Any]) -> nn.Module:
    """
    Build a SINGLE model from a *merged* config dict.
    Expected: cfg["model_name"] exists.
    """
    model_name = cfg.get("model_name", None) if type(cfg) == dict else cfg.model_name
    if model_name is None:
        raise ValueError("Missing required key 'model_name' in config.")

    lut = {
        "LT": _build_lt,
        "BBB": _build_bbb,
        "DSSM": _build_dssm,
        "VRNN": _build_vrnn,
        "DeepEns": _build_deep_ens,
        "MC-DO": _build_mcdo,
    }
    if model_name not in lut:
        raise ValueError(f"Unknown model_name '{model_name}'. Valid: {list(lut.keys())}")

    return lut[model_name](cfg)


if __name__ == "__main__":
    from pathlib import Path
    from utils.config_loader import load_common, load_all_models

    cfg_dir = Path("configs") / "e1_synthetic"
    common = load_common(cfg_dir / "common.json")
    models_cfg = load_all_models(cfg_dir)

    for name in sorted(models_cfg.keys()):
        cfg = dict(common)
        cfg.update(models_cfg[name])  # merge common + model
        model = build_model_from_cfg(cfg)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model_builders] {name:18s} model_name={cfg['model_name']:8s} params={n_params:,}")
