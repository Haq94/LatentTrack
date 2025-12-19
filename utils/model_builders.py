# utils/model_builders.py
from __future__ import annotations

from typing import Dict, Any, Optional

import torch
import torch.nn as nn

from models.latenttrack import LatentTrack
from models.backbones.gru_summarizer import GRUSummarizer, Enc
from models.predictor_template import predictor_template
from models.baselines.dssm import DSSM
from models.baselines.vrnn import VRNN
from models.baselines.bbb import BBBMLP
from models.baselines.deep_ensemble import DeepEnsemble
from models.baselines.mc_dropout import MCDropoutNet
from models.baselines.ttt import TTTWrapper
from models.baselines.mlp import MLP


class LTStack(nn.Module):
    """Wrapper for param counting / saving: enc + summ + lt_core."""
    def __init__(self, lt: LatentTrack, enc: nn.Module, summ: nn.Module):
        super().__init__()
        self.lt = lt
        self.enc = enc
        self.summ = summ


def _mcdo_base(x_dim: int, hidden_dim: int, dropout_p: float, y_dim: int = 1) -> nn.Module:
    return MLP(in_dim=x_dim, hidden=hidden_dim, out_dim=2 * y_dim, dropout_p=dropout_p)

def _get_x_dim(cfg: Dict[str, Any]) -> int:
    return int(cfg.get("data", {}).get("x_dim", 1))

def _get_y_dim(cfg: Dict[str, Any]) -> int:
    return int(cfg.get("data", {}).get("y_dim", 1))


# -------------------- Builders: individual models -------------------- #

def _build_lt(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    # New configs use "structured" (bool); old configs used "lt_structured"
    structured = bool(cfg["structured"])

    enc_dim = int(cfg["enc_dim"])
    lt_state_dim = int(cfg["lt_state_dim"])
    lt_feat_dim = int(cfg["lt_feat_dim"])
    lt_z_dim = int(cfg["lt_z_dim"])
    lt_K = int(cfg["lt_K"])                             # LT mixture components
    lt_head_only = bool(cfg["lt_head_only"])
    lt_kl_mc = int(cfg["lt_kl_mc"])
    lt_hyper_hidden_dim = int(cfg["lt_hyper_hidden_dim"])

    enc = Enc(x_dim=x_dim, y_dim=y_dim, enc_dim=enc_dim)
    summ = GRUSummarizer(in_dim=enc_dim, hidden_dim=lt_state_dim)
    predictor = predictor_template(x_dim=x_dim, y_dim=y_dim, hidden_dim=lt_feat_dim)

    lt_core = LatentTrack(
        s_dim=lt_state_dim,
        x_dim=x_dim,
        y_dim=y_dim,
        z_dim=lt_z_dim,
        K=lt_K,
        backbone=None,
        predictor=predictor,
        lt_head_only=lt_head_only,
        structured=structured,
        kl_mc=lt_kl_mc,
        hyper_hidden_dim=lt_hyper_hidden_dim,
    )
    return LTStack(lt_core, enc, summ)


def _build_dssm(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    return DSSM(
        x_dim=x_dim,
        y_dim=y_dim,
        h_dim=int(cfg["state_dim"]),
        z_dim=int(cfg["z_dim"]),
        e_dim=int(cfg["dssm_embed_dim"]),
        hidden_dim=int(cfg["dssm_mlp_dim"]),
    )


def _build_vrnn(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    return VRNN(
        x_dim=x_dim,
        y_dim=y_dim,
        h_dim=int(cfg["state_dim"]),
        z_dim=int(cfg["z_dim"]),
        latent_dim=int(cfg["vrnn_latent_dim"]),
        hidden_dim=int(cfg["vrnn_hidden_dim"]),
    )


def _build_bbb(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    return BBBMLP(in_dim=x_dim, hidden=int(cfg["hidden"]), out_dim=y_dim)


def _ens_base(in_dim: int, hidden: int, y_dim: int = 1) -> nn.Module:
    # Deterministic 2-hidden-layer MLP, outputs [mu, logvar] => 2*y_dim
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

    hidden_ens = int(cfg["hidden_ens"])
    M_ens = int(cfg["M_ens"])

    def ens_ctor():
        return _ens_base(x_dim, hidden_ens, y_dim)

    return DeepEnsemble(ens_ctor, M=M_ens)


def _build_mcdo(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    hidden = int(cfg["hidden_mcdo"])
    dropout_p = float(cfg["dropout_p"])

    base = _mcdo_base(x_dim, hidden, dropout_p, y_dim)
    return MCDropoutNet(base, p=dropout_p)


def _build_ttt(cfg: Dict[str, Any]) -> nn.Module:
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    hidden = int(cfg["hidden_ttt"])
    ttt_steps = int(cfg["ttt_steps"])
    ttt_lr = float(cfg["ttt_lr"])

    ttt_base = nn.Sequential(
        nn.Linear(x_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, y_dim),
    )
    return TTTWrapper(ttt_base, inner_steps=ttt_steps, lr=ttt_lr, weight_decay=0.0)


# -------------------- Public API -------------------- #

def build_model_from_cfg(cfg: Dict[str, Any]) -> nn.Module:
    """
    Build a SINGLE model from a run config dict.
    Expected: cfg["model_name"] exists (e.g., "BBB", "VRNN", "LT", "MC-DO", ...).
    """
    model_name = cfg.get("model_name", None)
    if model_name is None:
        raise ValueError("Missing required key 'model_name' in config.")

    lut = {
        "LT": _build_lt,
        "BBB": _build_bbb,
        "DSSM": _build_dssm,
        "VRNN": _build_vrnn,
        "DeepEns": _build_deep_ens,
        "MC-DO": _build_mcdo,
        "TTT": _build_ttt,
    }
    if model_name not in lut:
        raise ValueError(f"Unknown model_name '{model_name}'. Valid: {list(lut.keys())}")

    return lut[model_name](cfg)


def build_models_from_cfg(cfg: Dict[str, Any]) -> Dict[str, nn.Module]:
    """
    Backward-compatible helper:

    - If cfg contains model_name: build only that model and return {model_name: model}
    - Else: build ALL models (legacy usage for param tables)
    """
    if "model_name" in cfg:
        m = build_model_from_cfg(cfg)
        return {str(cfg["model_name"]): m}

    # Legacy "build all" path (used for old master/defaults style)
    # This expects old-style keys to exist; if you’ve moved to per-model JSONs,
    # prefer building each model by loading common.json + MODEL.json and calling
    # build_model_from_cfg on each.
    x_dim = _get_x_dim(cfg)
    y_dim = _get_y_dim(cfg)

    # ---- LatentTrack bundle ----
    enc = Enc(x_dim=x_dim, y_dim=y_dim, enc_dim=cfg["enc_dim"])
    summ = GRUSummarizer(in_dim=cfg["enc_dim"], hidden_dim=cfg["lt_state_dim"])
    predictor = predictor_template(x_dim=x_dim, y_dim=y_dim, hidden_dim=cfg["lt_feat_dim"])

    lt_core = LatentTrack(
        s_dim=cfg["lt_state_dim"],
        x_dim=x_dim,
        y_dim=y_dim,
        z_dim=cfg["lt_z_dim"],
        K=cfg["lt_K"],
        backbone=None,
        predictor=predictor,
        lt_head_only=cfg["lt_head_only"],
        structured=cfg["lt_structured"],
        kl_mc=cfg["lt_kl_mc"],
        hyper_hidden_dim=cfg["lt_hyper_hidden_dim"],
    )
    lt = LTStack(lt_core, enc, summ)

    dssm = DSSM(
        x_dim=x_dim, y_dim=y_dim,
        h_dim=cfg["state_dim"],
        z_dim=cfg["z_dim"],
        e_dim=cfg["dssm_embed_dim"],
        hidden_dim=cfg["dssm_mlp_dim"],
    )

    vrnn = VRNN(
        x_dim=x_dim, y_dim=y_dim,
        h_dim=cfg["state_dim"],
        z_dim=cfg["z_dim"],
        latent_dim=cfg["vrnn_latent_dim"],
        hidden_dim=cfg["vrnn_hidden_dim"],
    )

    bbb = BBBMLP(in_dim=x_dim, hidden=cfg["hidden"], out_dim=y_dim)

    def ens_ctor():
        return _mcdo_base(x_dim, cfg["hidden_ens"], cfg["dropout_p"], y_dim)

    deep_ens = DeepEnsemble(ens_ctor, M=cfg["M_ens"])

    mcdo_base = _mcdo_base(x_dim, cfg["hidden_mcdo"], cfg["dropout_p"], y_dim)
    mcdo = MCDropoutNet(mcdo_base, p=cfg["dropout_p"])

    ttt_base = nn.Sequential(
        nn.Linear(x_dim, cfg["hidden_ttt"]),
        nn.ReLU(),
        nn.Linear(cfg["hidden_ttt"], y_dim),
    )
    ttt = TTTWrapper(ttt_base, inner_steps=cfg["ttt_steps"], lr=cfg["ttt_lr"], weight_decay=0.0)

    return {
        "LT": lt,
        "DSSM": dssm,
        "VRNN": vrnn,
        "BBB": bbb,
        "DeepEns": deep_ens,
        "MC-DO": mcdo,
        "TTT": ttt,
    }

if __name__ == "__main__":
    from pathlib import Path
    from utils.config_loader import load_common, load_all_models

    cfg_dir = Path("configs") / "e1_synthetic"
    common = load_common(cfg_dir / "common.json")
    models_cfg = load_all_models(cfg_dir)

    for name in sorted(models_cfg.keys()):
        cfg = common.copy()
        cfg.update(models_cfg[name])  # compose inline (2 lines, no magic)

        model = build_model_from_cfg(cfg)
        n_params = sum(p.numel() for p in model.parameters())
        print(f"[model_builders] {name:18s} model_name={cfg['model_name']:8s} params={n_params:,}")


