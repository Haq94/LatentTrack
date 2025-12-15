# utils/print_param_table.py

import os
import argparse
import torch
import torch.nn as nn

from utils.param_counter import count_parameters, count_test_parameters
from models.latenttrack import LatentTrack
from models.baselines.dssm import DSSM
from models.baselines.vrnn import VRNN
from models.baselines.bbb import BBBMLP
from models.baselines.deep_ensemble import DeepEnsemble
from models.baselines.mc_dropout import MCDropoutNet
from models.baselines.ttt import TTTWrapper
from models.baselines.mlp import MLP
from models.backbones.gru_summarizer import GRUSummarizer, Enc
from training.train_latenttrack import make_predictor_template

class LTStack(nn.Module):
    """
    Full test-time LatentTrack stack for E1:
      - Enc(x_t, y_t) -> e_t
      - GRUSummarizer(s_{t-1}, e_t) -> s_t
      - LatentTrack(s_t, x_t) -> predictive Gaussian head

    We use this wrapper purely for parameter counting.
    """
    def __init__(self, lt: LatentTrack, enc: nn.Module, summ: nn.Module):
        super().__init__()
        self.lt = lt
        self.enc = enc
        self.summ = summ



def make_mcdo_base(in_dim: int, hidden: int, dropout_p: float, y_dim: int = 1):
    out_dim = 2 * y_dim
    return MLP(in_dim=in_dim, hidden=hidden, out_dim=out_dim, dropout_p=dropout_p)


def build_models(args):
    x_dim = args.x_dim
    y_dim = 1

    # ----- LatentTrack stack: Enc + GRU summarizer + LT -----
    # This mirrors what is done in train_latenttrack.py for E1:
    #   enc  = Enc(x_dim, y_dim, enc_dim)
    #   summ = GRUSummarizer(in_dim=enc_dim, hidden_dim=lt_state_dim)
    #   lt   = LatentTrack(...)

    enc = Enc(x_dim=x_dim, y_dim=y_dim, enc_dim=args.enc_dim)

    summ = GRUSummarizer(
        in_dim=args.enc_dim,
        hidden_dim=args.lt_state_dim,
    )

    # Predictor template for LT-full (E1), end with 2*y_dim outputs
    predictor = make_predictor_template(x_dim=x_dim, y_dim=y_dim, hidden_dim=args.lt_feat_dim)
    # predictor = nn.Sequential(
    #     nn.Linear(x_dim, args.lt_feat_dim),
    #     nn.ReLU(),
    #     nn.Linear(args.lt_feat_dim, args.lt_feat_dim),
    #     nn.ReLU(),
    #     nn.Linear(args.lt_feat_dim, 2 * y_dim),
    # )

    lt_core = LatentTrack(
        s_dim=args.lt_state_dim,
        x_dim=x_dim,
        y_dim=y_dim,
        z_dim=args.lt_z_dim,
        K=args.lt_K,
        backbone=None,               # currently unused
        predictor=predictor,
        lt_head_only=args.lt_head_only,
        structured=args.lt_structured,
        kl_mc=args.lt_kl_mc,
        hyper_hidden_dim=args.lt_hyper_hidden_dim,
    )

    lt = LTStack(lt_core, enc, summ)   # <- composite model we’ll count

    # ----- DSSM / VRNN / BBB / ensembles / MC-DO / TTT -----
    dssm = DSSM(
        x_dim=x_dim,
        y_dim=y_dim,
        h_dim=args.state_dim,
        z_dim=args.z_dim,
        e_dim=args.dssm_embed_dim,
        hidden_dim=args.dssm_mlp_dim,
    )

    vrnn = VRNN(
        x_dim=x_dim,
        y_dim=y_dim,
        h_dim=args.state_dim,
        z_dim=args.z_dim,
        latent_dim=args.vrnn_latent_dim,
        hidden_dim=args.vrnn_hidden_dim,
    )

    bbb = BBBMLP(in_dim=x_dim, hidden=args.hidden, out_dim=y_dim)

    # Deep ensemble: Gaussian heads, same as in train_baselines.py
    def ens_ctor():
        return make_mcdo_base(x_dim, args.hidden_ens, args.dropout_p, y_dim)

    deep_ens = DeepEnsemble(ens_ctor, M=args.M_ens)

    # MC-dropout
    mcdo_base = make_mcdo_base(x_dim, args.hidden_mcdo, args.dropout_p, y_dim)
    mcdo = MCDropoutNet(mcdo_base, p=args.dropout_p)

    # TTT wrapper
    ttt_base = nn.Sequential(
        nn.Linear(x_dim, args.hidden_ttt),
        nn.ReLU(),
        nn.Linear(args.hidden_ttt, y_dim),
    )
    ttt = TTTWrapper(ttt_base, inner_steps=args.ttt_steps, lr=args.ttt_lr, weight_decay=0.0)

    return {
        "LT": lt,
        "DSSM": dssm,
        "VRNN": vrnn,
        "BBB": bbb,
        "DeepEns": deep_ens,
        "MC-DO": mcdo,
        "TTT": ttt,
    }

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--x_dim", type=int, default=1,
                help="Input dim (1 for SyntheticE1, set >1 for real data)")

    # Shared dims (used by some baselines)
    p.add_argument("--hidden", type=int, default=96,
                help="Hidden size for generic MLP baselines (BBB etc.)")
    p.add_argument("--state_dim", type=int, default=32,
                help="RNN state size for VRNN / DSSM")
    p.add_argument("--z_dim", type=int, default=8,
                help="Latent z dim for VRNN / DSSM")
    p.add_argument("--dropout_p", type=float, default=0.1)

    # DSSM-specific
    p.add_argument("--dssm_embed_dim", type=int, default=70,
                help="Embed dim phi_e([x_t,y_t]) in DSSM")
    p.add_argument("--dssm_mlp_dim", type=int, default=55,
                help="Hidden dim in DSSM decoder")
    
    # VRNN-specific
    p.add_argument("--vrnn_latent_dim", type=int, default=24,
                   help="Latent embedding dim for VRNN phi_x, phi_z")
    p.add_argument("--vrnn_hidden_dim", type=int, default=128,
                   help="Hidden dim for VRNN prior/enc/dec MLPs")

    # LatentTrack specifics (E1, LT-full)
    p.add_argument("--lt_state_dim", type=int, default=32,
                help="LT GRU summarizer state dim s_t")
    p.add_argument("--lt_feat_dim", type=int, default=16,
                help="Width of predictor template for LT-full")
    p.add_argument("--lt_z_dim", type=int, default=8,
                help="Latent z dim for LT")
    p.add_argument("--lt_K", type=int, default=1,
                help="Number of predictive mixture components / samples")
    p.add_argument("--lt_head_only", action="store_true",
                help="Use LT-head (not used for 1D toy; default is LT-full)")
    p.add_argument("--lt_structured", action="store_true",
                help="Use structured covariance (if implemented)")
    p.add_argument("--lt_kl_mc", type=int, default=3,
                help="MC samples for KL in LT")
    p.add_argument("--enc_dim", type=int, default=16,
                help="Encoder feature dim for LT (Enc(x,y) -> e_t)")
    p.add_argument("--lt_hyper_hidden_dim", type=int, default=38,
                help="LT Hypernetwork hidden dim")

    # Deep ensemble / MC-DO / TTT widths
    p.add_argument("--hidden_ens", type=int, default=68,
                help="Hidden size per Deep Ensemble member")
    p.add_argument("--M_ens", type=int, default=4,
                help="Number of Deep Ensemble members")    
    p.add_argument("--hidden_mcdo", type=int, default=136,
                help="Hidden size for MC-Dropout MLP")
    
    p.add_argument("--hidden_ttt", type=int, default=96,
                help="Hidden size for TTT base network")
    p.add_argument("--ttt_steps", type=int, default=1,
                help="Inner-loop steps for TTT")
    p.add_argument("--ttt_lr", type=float, default=1e-3,
                help="Inner-loop lr for TTT")
    
    p.add_argument(
        "--save_json",
        type=str,
        default='configs\\e1_synthetic_config.json',
        help="Optional path to save args + param counts as JSON",
    )

    args = p.parse_args()

    models = build_models(args)

    results = {}
    print("Model\tTotalParams\tTestParams")
    for name, m in models.items():
        total = count_parameters(m)

        if name == "LT":
            test_only = count_test_parameters(m, exclude_substrings=["posterior"])
        elif name == "DSSM":
            test_only = count_test_parameters(m, exclude_substrings=["post_net"])
        elif name == "VRNN":
            test_only = count_test_parameters(m, exclude_substrings=["enc"])
        else:
            test_only = count_parameters(m)

        print(f"{name}\t{total}\t{test_only}")
        results[name] = {
            "total_params": int(total),
            "test_params": int(test_only),
        }

    # Optional JSON export: args + param counts
    if args.save_json:
        import json

        out = {
            "args": vars(args),      # all dims / hyperparams used
            "param_counts": results, # per-model parameter table
        }
        os.makedirs(os.path.dirname(args.save_json), exist_ok=True)
        with open(args.save_json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"\nSaved param config to {args.save_json}")

if __name__ == "__main__":
    main()
