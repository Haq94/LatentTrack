"""
Train baselines on a 1D streaming regression task (SyntheticE1).

This version trains all baselines with an *exact window* trainer with stride:
we materialize the full stream (length T), then in each epoch iterate over
overlapping windows [t, t+W) with stride S, accumulate loss over the window,
and do a single optimizer step per window.

Models:
  - bbb            : Bayes-by-Backprop MLP (ELBO)
  - dssm           : Deterministic+Stochastic SSM (stateful ELBO)
  - vrnn           : Variational RNN (stateful ELBO)
  - deep_ensemble  : Deep ensemble of M MLPs (MSE)
  - mc_dropout     : MLP with MC dropout at test time (MSE)
  - ttt            : Test-time training wrapper around an MLP (MSE)
"""

import argparse
import math
from typing import Dict, Tuple, List, Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader

# ---------------------------------------------------------
# Models
# ---------------------------------------------------------

try:
    from bbb import BBBMLP, elbo_bbb  # type: ignore
    from deep_ensemble import DeepEnsemble  # type: ignore
    from dssm import DSSM  # type: ignore
    from mc_dropout import MCDropoutNet  # type: ignore
    from ttt import TTTWrapper  # type: ignore
    from vrnn import VRNN  # type: ignore
except Exception:
    # allow running from repo root by tweaking sys.path if needed
    import sys
    import os

    here = os.path.dirname(os.path.abspath(__file__))
    if here not in sys.path:
        sys.path.append(here)
    from models.baselines.bbb import BBBMLP, elbo_bbb  # type: ignore
    from models.baselines.deep_ensemble import DeepEnsemble  # type: ignore
    from models.baselines.dssm import DSSM  # type: ignore
    from models.baselines.mc_dropout import MCDropoutNet  # type: ignore
    from models.baselines.ttt import TTTWrapper  # type: ignore
    from models.baselines.vrnn import VRNN  # type: ignore
    from data.synthetic_e1 import SyntheticE1
    from utils.weights import WindowWeighter

class MLP(nn.Module):
    """Simple 2-layer MLP used by several baselines."""
    def __init__(self, in_dim: int = 1, hidden: int = 128, out_dim: int = 1, dropout_p: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ---------------------------------------------------------
# Helper: materialize full stream as tensors
# ---------------------------------------------------------


def materialize_stream(args, seed=None):
    """
    Build a full E1 stream as tensors x_seq, y_seq on CPU.
    If seed is provided, override args.seed for this realization.
    """
    use_seed = args.seed if seed is None else int(seed)
    ds = SyntheticE1(T=args.T, seed=use_seed)
    loader = DataLoader(ds, batch_size=1)
    xs, ys = [], []
    for x, y, t in loader:
        xs.append(x)
        ys.append(y)
    x_seq = torch.cat(xs, dim=0)  # [T,1]
    y_seq = torch.cat(ys, dim=0)
    return x_seq, y_seq

# ---------------------------------------------------------
# Training loops (exact window with stride)
# ---------------------------------------------------------


def window_iter(T: int, W: int, S: int):
    """Yield (start, end) indices for overlapping windows [start, end)."""
    if W <= 0:
        raise ValueError("window W must be positive")
    if S <= 0:
        raise ValueError("stride S must be positive")
    t = 0
    while t < T:
        end = min(t + W, T)
        if end - t <= 0:
            break
        yield t, end
        t += S


def train_bbb(args):
    device = args.device
    x_seq, y_seq = materialize_stream(args)
    x_seq = x_seq.to(device)
    y_seq = y_seq.to(device)
    T = x_seq.shape[0]

    model = BBBMLP(in_dim=1, hidden=args.hidden, out_dim=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        model.train()
        logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        n = 0
        for start, end in window_iter(T, args.window, args.stride):
            x_win = x_seq[start:end]  # [L,1]
            y_win = y_seq[start:end]  # [L,1]
            elbo, stats = elbo_bbb(model, x_win, y_win, beta=args.beta)
            loss = -elbo
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            for k in logs:
                logs[k] += stats[k]
            n += 1
        for k in logs:
            logs[k] /= max(1, n)
        print(f"[BBB][ep {ep}] ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")

    eval_regression(model, device, args)


def train_dssm(args):
    device = args.device

    model = DSSM(      
        x_dim=1,
        y_dim=1,
        h_dim=args.state_dim,
        z_dim=args.z_dim,
        embed_dim=args.dssm_embed_dim,
        mlp_dim=args.dssm_mlp_dim,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    W = args.window
    S = args.stride

    # weighting helper (match LT: "uniform", "fixed_recency", or "surprise")
    weighter = WindowWeighter(
        weighting=getattr(args, "weighting", "uniform"),
        recency_lambda=getattr(args, "recency_lambda", 1.0),
        surprise_alpha=getattr(args, "surprise_alpha", 1.0),
        ema_alpha=getattr(args, "ema_alpha", 0.9),
    )

    for ep in range(1, args.epochs + 1):
        # new E1 realization each epoch (more realistic streaming)
        x_seq, y_seq = materialize_stream(
            args, seed=args.seed + 1000 * (ep - 1)
        )
        x_seq = x_seq.to(device)
        y_seq = y_seq.to(device)
        T = x_seq.shape[0]

        model.train()
        weighter.reset()  # reset EMA at start of epoch

        logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        n = 0  # time-step count used in logs

        for t in range(T):
            # stride-gated update: only update when (t+1) % S == 0 or at stream end
            end = t + 1
            do_update = (end % S == 0) or (end == T)
            if not do_update:
                continue

            start = max(0, end - W)
            L = end - start
            if L <= 0:
                continue

            # local truncated-BPTT window [start, end)
            h = model.init_state(batch_size=1, device=device)
            elbos: List[torch.Tensor] = []
            nlls: List[float] = []
            kls: List[float] = []

            for u in range(start, end):
                x_u = x_seq[u:u+1]  # [1,1]
                y_u = y_seq[u:u+1]
                elbo_u, stats_u, h = model.elbo_step(h, x_u, y_u, beta=args.beta)
                elbos.append(elbo_u)
                nlls.append(float(stats_u.get("nll", 0.0)))
                kls.append(float(stats_u.get("kl", 0.0)))

                # accumulate unweighted logs for reporting
                for k in logs:
                    logs[k] += stats_u[k]
                n += 1

            elbos_t = torch.stack(elbos)                     # [L]
            nlls_t = torch.tensor(nlls, device=device)       # [L]

            # window weights (uniform / recency / surprise)
            w = weighter.compute_weights(nlls_t)             # [L]
            den = torch.clamp(w.sum(), min=1e-8)
            total_elbo = (w * elbos_t).sum() / den
            loss = -total_elbo

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

        for k in logs:
            logs[k] /= max(1, n)
        print(f"[DSSM][ep {ep}] ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")

    eval_regression_stateful(model, device, args)


def train_vrnn(args):
    device = args.device
    x_seq, y_seq = materialize_stream(args)
    x_seq = x_seq.to(device)
    y_seq = y_seq.to(device)
    T = x_seq.shape[0]

    model = VRNN(x_dim=1, y_dim=1, h_dim=args.state_dim, z_dim=args.z_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        model.train()
        logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        n = 0
        for start, end in window_iter(T, args.window, args.stride):
            L = end - start
            h = model.init_state(batch_size=1, device=device)
            total_elbo = 0.0
            for t in range(start, end):
                x_t = x_seq[t:t+1]
                y_t = y_seq[t:t+1]
                elbo_t, stats_t, h = model.elbo_step(h, x_t, y_t, beta=args.beta)
                total_elbo = total_elbo + elbo_t
                for k in logs:
                    logs[k] += stats_t[k]
                n += 1
            loss = -total_elbo / float(L)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
        for k in logs:
            logs[k] /= max(1, n)
        print(f"[VRNN][ep {ep}] ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")

    eval_regression_stateful(model, device, args)


def train_deep_ensemble(args):
    device = args.device
    x_seq, y_seq = materialize_stream(args)
    x_seq = x_seq.to(device)
    y_seq = y_seq.to(device)
    T = x_seq.shape[0]

    def ctor():
        return MLP(in_dim=1, hidden=args.hidden, out_dim=1, dropout_p=args.dropout_p)

    ens = DeepEnsemble(ctor, M=args.M).to(device)
    opts = [torch.optim.Adam(m.parameters(), lr=args.lr) for m in ens.members]

    for ep in range(1, args.epochs + 1):
        logs = {"mse": 0.0}
        n = 0
        for start, end in window_iter(T, args.window, args.stride):
            x_win = x_seq[start:end]  # [L,1]
            y_win = y_seq[start:end]
            preds = [m(x_win) for m in ens.members]
            losses = [F.mse_loss(p, y_win) for p in preds]
            for opt in opts:
                opt.zero_grad(set_to_none=True)
            # backprop all members; retain graph for all but last
            for i, L_i in enumerate(losses):
                retain = (i < len(losses) - 1)
                L_i.backward(retain_graph=retain)
            for opt, m in zip(opts, ens.members):
                if args.grad_clip > 0:
                    nn.utils.clip_grad_norm_(m.parameters(), args.grad_clip)
                opt.step()
            logs["mse"] += sum(L_i.item() for L_i in losses) / float(len(losses))
            n += 1
        logs["mse"] /= max(1, n)
        print(f"[DeepEns][ep {ep}] MSE {logs['mse']:.4f}")

    eval_regression_ensemble(ens, device, args)


def train_mc_dropout(args):
    device = args.device
    x_seq, y_seq = materialize_stream(args)
    x_seq = x_seq.to(device)
    y_seq = y_seq.to(device)
    T = x_seq.shape[0]

    base = MLP(in_dim=1, hidden=args.hidden, out_dim=1, dropout_p=args.dropout_p).to(device)
    model = MCDropoutNet(base, p=args.dropout_p).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        model.train()
        logs = {"mse": 0.0}
        n = 0
        for start, end in window_iter(T, args.window, args.stride):
            x_win = x_seq[start:end]
            y_win = y_seq[start:end]
            yhat = model(x_win)
            loss = F.mse_loss(yhat, y_win)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            logs["mse"] += loss.item()
            n += 1
        logs["mse"] /= max(1, n)
        print(f"[MC-Dropout][ep {ep}] MSE {logs['mse']:.4f}")

    eval_regression_mcdo(model, device, args)


def train_ttt(args):
    device = args.device
    x_seq, y_seq = materialize_stream(args)
    x_seq = x_seq.to(device)
    y_seq = y_seq.to(device)
    T = x_seq.shape[0]

    base = MLP(in_dim=1, hidden=args.hidden, out_dim=1, dropout_p=args.dropout_p).to(device)
    model = TTTWrapper(base, inner_steps=args.ttt_steps, lr=args.ttt_lr, weight_decay=0.0).to(device)
    opt = torch.optim.Adam(model.base.parameters(), lr=args.lr)

    # Train base normally with MSE using windowed TBPTT-style batches
    for ep in range(1, args.epochs + 1):
        model.train()
        logs = {"mse": 0.0}
        n = 0
        for start, end in window_iter(T, args.window, args.stride):
            x_win = x_seq[start:end]
            y_win = y_seq[start:end]
            yhat = model.base(x_win)
            loss = F.mse_loss(yhat, y_win)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.base.parameters(), args.grad_clip)
            opt.step()
            logs["mse"] += loss.item()
            n += 1
        logs["mse"] /= max(1, n)
        print(f"[TTT(base train)][ep {ep}] MSE {logs['mse']:.4f}")

    eval_regression_ttt(model, device, args)


# ---------------------------------------------------------
# Evaluation helpers (unchanged semantics)
# ---------------------------------------------------------


@torch.no_grad()
def eval_regression(model, device, args):
    """Evaluation for BBB-style predictive models with model.predict(x, K)."""
    model.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0
    n = 0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        mean, _ = model.predict(x, K=args.K)
        mse += F.mse_loss(mean, y).item()
        n += 1
    print(f"[test][BBB] MSE {mse / max(1, n):.4f}")


@torch.no_grad()
def eval_regression_stateful(model, device, args):
    """Evaluation for stateful models (VRNN, DSSM) with hidden state."""
    model.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    h = model.init_state(1, device=device)
    mse = 0.0
    n = 0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        # Prior-only predictive
        mean, _ = model.predict(h, x, K=args.K)
        mse += F.mse_loss(mean, y).item()
        # Roll state with a training-like step (filtering-style) without grad
        elbo, stats, h = model.elbo_step(h, x, y, beta=args.beta)
        h = h.detach()
        n += 1
    print(f"[test][stateful] MSE {mse / max(1, n):.4f}")


@torch.no_grad()
def eval_regression_ensemble(ens, device, args):
    ens.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0
    n = 0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        mean, var = ens.predict(x)
        mse += F.mse_loss(mean, y).item()
        n += 1
    print(f"[test][DeepEns] MSE {mse / max(1, n):.4f}")


@torch.no_grad()
def eval_regression_mcdo(model, device, args):
    model.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0
    n = 0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        mean, var = model.predict(x, K=args.K)
        mse += F.mse_loss(mean, y).item()
        n += 1
    print(f"[test][MC-Dropout] MSE {mse / max(1, n):.4f}")


@torch.no_grad()
def eval_regression_ttt(model, device, args):
    model.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0
    n = 0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        if args.ttt_supervised:
            # Supervised adaptation at test time
            yhat = model.adapt_and_predict(x, y=y, loss_fn=F.mse_loss, unsupervised=False)
        else:
            # Unsupervised entropy minimization on logits (for classification use)
            yhat = model.predict(x)
        mse += F.mse_loss(yhat, y).item()
        n += 1
    print(f"[test][TTT] MSE {mse / max(1, n):.4f}")


# ---------------------------------------------------------
# Main
# ---------------------------------------------------------


def main():
    p = argparse.ArgumentParser(description="Train baselines on E1 with exact windows.")
    p.add_argument("--model", type=str,
                   choices=["bbb", "dssm", "vrnn", "deep_ensemble", "mc_dropout", "ttt"], default="dssm")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--T", type=int, default=12000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.0,
                   help="KL weight (for ELBO baselines)")
    p.add_argument("--K", type=int, default=20,
                   help="Predictive MC samples for Bayesian/stateful models")

    p.add_argument("--hidden", type=int, default=128,
                   help="Hidden size for MLP baselines")
    p.add_argument("--dropout_p", type=float, default=0.1,
                   help="Dropout prob for MLP/mc_dropout")
    p.add_argument("--M", type=int, default=5,
                   help="Ensemble size for deep ensemble")
    p.add_argument("--state_dim", type=int, default=128,
                   help="Deterministic state size for DSSM/VRNN")
    p.add_argument("--z_dim", type=int, default=16,
                   help="Latent z dim for DSSM/VRNN")

    # Windowed trainer hyperparameters
    p.add_argument("--window", type=int, default=256,
                   help="Exact window length W for TBPTT/mini-batches")
    p.add_argument("--stride", type=int, default=32,
                   help="Stride S between window starts")

    # TTT
    p.add_argument("--ttt_steps", type=int, default=1,
                   help="Inner-loop steps for TTT at test time")
    p.add_argument("--ttt_lr", type=float, default=1e-3,
                   help="Inner-loop lr for TTT")
    p.add_argument("--ttt_supervised", action="store_true",
                   help="Use supervised adaptation at test time (regression)")

    args = p.parse_args()

    torch.manual_seed(args.seed)

    if args.model == "bbb":
        train_bbb(args)
    elif args.model == "dssm":
        train_dssm(args)
    elif args.model == "vrnn":
        train_vrnn(args)
    elif args.model == "deep_ensemble":
        train_deep_ensemble(args)
    elif args.model == "mc_dropout":
        train_mc_dropout(args)
    elif args.model == "ttt":
        train_ttt(args)
    else:
        raise ValueError(f"Unknown model {args.model}")


if __name__ == "__main__":
    main()
