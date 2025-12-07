# utils/print_param_table.py

import argparse
import torch

from utils.param_counter import count_parameters, count_test_parameters

from models.latenttrack import LatentTrack
from models.baselines.dssm import DSSM
from models.baselines.vrnn import VRNN
from models.baselines.bbb import BBBMLP
from models.baselines.deep_ensemble import DeepEnsemble
from models.baselines.mc_dropout import MCDropoutNet
from models.baselines.ttt import TTTWrapper
from models.baselines.mlp import MLP

# If MLP isn't exposed in mc_dropout.py, you can just copy the simple
# MLP from train_baselines.py instead of importing it.


def make_mcdo_base(in_dim: int, hidden: int, dropout_p: float, y_dim: int = 1):
    out_dim = 2 * y_dim
    return MLP(in_dim=in_dim, hidden=hidden, out_dim=out_dim, dropout_p=dropout_p)


def build_models(args):
    """
    Build one instance of each model for param counting only.
    We use your default dims from train_baselines.py.
    """
    x_dim = args.x_dim
    y_dim = 1

    # LatentTrack backbone/predictor here is schematic; you should match
    # whatever you're actually using in train_latenttrack.py
    backbone = torch.nn.Identity()
    predictor = torch.nn.Sequential(
        torch.nn.Linear(args.lt_feat_dim, args.lt_feat_dim),
        torch.nn.ReLU(),
        torch.nn.Linear(args.lt_feat_dim, 2 * y_dim),
    )

    lt = LatentTrack(
        s_dim=args.lt_state_dim,
        x_dim=x_dim,
        y_dim=y_dim,
        z_dim=args.lt_z_dim,
        K=args.lt_K,
        backbone=backbone,
        predictor=predictor,
        lt_head_only=args.lt_head_only,
        structured=args.lt_structured,
        kl_mc=args.lt_kl_mc,
    )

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
    )

    bbb = BBBMLP(in_dim=x_dim, hidden=args.hidden, out_dim=y_dim)

    # Deep ensemble: Gaussian heads, same as in train_baselines.py
    def ens_ctor():
        return make_mcdo_base(x_dim, args.hidden_ens, args.dropout_p, y_dim)

    deep_ens = DeepEnsemble(ens_ctor, M=args.M_ens)

    # MC-dropout
    mcdo_base = make_mcdo_base(x_dim, args.hidden_mcdo, args.dropout_p, y_dim)
    mcdo = MCDropoutNet(mcdo_base, p=args.dropout_p)

    # TTT wrapper (test-time train)
    ttt_base = torch.nn.Sequential(
        torch.nn.Linear(x_dim, args.hidden_ttt),
        torch.nn.ReLU(),
        torch.nn.Linear(args.hidden_ttt, y_dim),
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
    p.add_argument("--x_dim", type=int, default=1, help="Input dim (1 for SyntheticE1, set >1 for real data)")
    # Shared dims
    p.add_argument("--hidden", type=int, default=128)
    p.add_argument("--state_dim", type=int, default=128)
    p.add_argument("--z_dim", type=int, default=16)
    p.add_argument("--dropout_p", type=float, default=0.1)

    # DSSM-specific
    p.add_argument("--dssm_embed_dim", type=int, default=128)
    p.add_argument("--dssm_mlp_dim", type=int, default=128)

    # LatentTrack specifics (match your actual LT config)
    p.add_argument("--lt_state_dim", type=int, default=128)
    p.add_argument("--lt_feat_dim", type=int, default=128)
    p.add_argument("--lt_z_dim", type=int, default=8)
    p.add_argument("--lt_K", type=int, default=4)
    p.add_argument("--lt_head_only", action="store_true")
    p.add_argument("--lt_structured", action="store_true")
    p.add_argument("--lt_kl_mc", type=int, default=3)

    # Deep ensemble / MC-DO / TTT widths
    p.add_argument("--hidden_ens", type=int, default=192)
    p.add_argument("--M_ens", type=int, default=4)
    p.add_argument("--hidden_mcdo", type=int, default=384)
    p.add_argument("--hidden_ttt", type=int, default=128)
    p.add_argument("--ttt_steps", type=int, default=1)
    p.add_argument("--ttt_lr", type=float, default=1e-3)

    args = p.parse_args()

    models = build_models(args)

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


if __name__ == "__main__":
    main()
