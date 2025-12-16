# utils/model_builders.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Any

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
    """Wrapper for param counting: enc + summ + lt_core."""
    def __init__(self, lt: LatentTrack, enc: nn.Module, summ: nn.Module):
        super().__init__()
        self.lt = lt
        self.enc = enc
        self.summ = summ

def _mcdo_base(in_dim: int, hidden: int, dropout_p: float, y_dim: int = 1) -> nn.Module:
    return MLP(in_dim=in_dim, hidden=hidden, out_dim=2 * y_dim, dropout_p=dropout_p)


def build_models_from_cfg(cfg: Dict[str, Any]) -> Dict[str, nn.Module]:
    """
    Build all models from a single config dict.
    Expects a schema like cfg['model']['...'] and cfg['data']['x_dim'].
    """
    x_dim = int(cfg.get("data", {}).get("x_dim", 1))
    y_dim = 1

    mcfg = cfg["model"]

    # ---- LatentTrack bundle ----
    enc = Enc(x_dim=x_dim, y_dim=y_dim, enc_dim=mcfg["enc_dim"])
    summ = GRUSummarizer(in_dim=mcfg["enc_dim"], hidden_dim=mcfg["lt_state_dim"])
    predictor = predictor_template(x_dim=x_dim, y_dim=y_dim, hidden_dim=mcfg["lt_feat_dim"])

    lt_core = LatentTrack(
        s_dim=mcfg["lt_state_dim"],
        x_dim=x_dim,
        y_dim=y_dim,
        z_dim=mcfg["lt_z_dim"],
        K=mcfg["lt_K"],
        backbone=None,
        predictor=predictor,
        lt_head_only=mcfg.get("lt_head_only", False),
        structured=mcfg.get("lt_structured", False),
        kl_mc=mcfg.get("lt_kl_mc", 3),
        hyper_hidden_dim=mcfg.get("lt_hyper_hidden_dim", 38),
    )
    lt = LTStack(lt_core, enc, summ)

    # ---- DSSM / VRNN / BBB ----
    dssm = DSSM(
        x_dim=x_dim, y_dim=y_dim,
        h_dim=mcfg["state_dim"],
        z_dim=mcfg["z_dim"],
        e_dim=mcfg["dssm_embed_dim"],
        hidden_dim=mcfg["dssm_mlp_dim"],
    )

    vrnn = VRNN(
        x_dim=x_dim, y_dim=y_dim,
        h_dim=mcfg["state_dim"],
        z_dim=mcfg["z_dim"],
        latent_dim=mcfg["vrnn_latent_dim"],
        hidden_dim=mcfg["vrnn_hidden_dim"],
    )

    bbb = BBBMLP(in_dim=x_dim, hidden=mcfg["hidden"], out_dim=y_dim)

    # ---- Deep ensemble ----
    def ens_ctor():
        return _mcdo_base(x_dim, mcfg["hidden_ens"], mcfg["dropout_p"], y_dim)

    deep_ens = DeepEnsemble(ens_ctor, M=mcfg["M_ens"])

    # ---- MC-dropout ----
    mcdo_base = _mcdo_base(x_dim, mcfg["hidden_mcdo"], mcfg["dropout_p"], y_dim)
    mcdo = MCDropoutNet(mcdo_base, p=mcfg["dropout_p"])

    # ---- TTT ----
    ttt_base = nn.Sequential(
        nn.Linear(x_dim, mcfg["hidden_ttt"]),
        nn.ReLU(),
        nn.Linear(mcfg["hidden_ttt"], y_dim),
    )
    ttt = TTTWrapper(ttt_base, inner_steps=mcfg["ttt_steps"], lr=mcfg["ttt_lr"], weight_decay=0.0)

    return {
        "LT": lt,
        "DSSM": dssm,
        "VRNN": vrnn,
        "BBB": bbb,
        "DeepEns": deep_ens,
        "MC-DO": mcdo,
        "TTT": ttt,
    }
