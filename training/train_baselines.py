# training\train_baseline.py

"""
Train baselines on a 1D streaming regression task (SyntheticE1).

This version trains all baselines with a streaming-style trainer:
we materialize the full stream (length T), then in each epoch iterate over
overlapping windows [start, end) with stride S. For each stride event we
accumulate loss over the window and do a single optimizer step.

Models:
  - bbb            : Bayes-by-Backprop MLP (Gaussian ELBO)
  - dssm           : Deterministic+Stochastic SSM (stateful Gaussian ELBO)
  - vrnn           : Variational RNN (stateful Gaussian ELBO)
  - deep_ensemble  : Deep ensemble of Gaussian MLPs (Gaussian NLL)
  - mc_dropout     : Gaussian MLP with MC dropout at test time (Gaussian NLL)
  - ttt            : Test-time training wrapper around an MLP (MSE)
"""

import sys
import os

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

from models.baselines.bbb import BBBMLP, elbo_bbb  # type: ignore
from models.baselines.deep_ensemble import DeepEnsemble  # type: ignore
from models.baselines.dssm import DSSM  # type: ignore
from models.baselines.mc_dropout import MCDropoutNet  # type: ignore
from models.baselines.ttt import TTTWrapper  # type: ignore
from models.baselines.vrnn import VRNN  # type: ignore
from models.baselines.mlp import MLP
from data.synthetic_e1 import SyntheticE1
from utils.weights import WindowWeighter
from utils.config_loader import parse_args_with_config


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

    W = args.window
    S = args.stride

    weighter = WindowWeighter(
        weighting=getattr(args, "weighting", "uniform"),
        recency_lambda=getattr(args, "recency_lambda", 1.0),
        surprise_alpha=getattr(args, "surprise_alpha", 1.0),
        ema_alpha=getattr(args, "ema_alpha", 0.9),
    )

    for ep in range(1, args.epochs + 1):
        model.train()
        weighter.reset()
        logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        n = 0  # time-step counter

        for t in range(T):
            end = t + 1
            do_update = (end % S == 0) or (end == T)
            if not do_update:
                continue

            start = max(0, end - W)
            L = end - start
            if L <= 0:
                continue

            nlls: List[torch.Tensor] = []
            elbos: List[torch.Tensor] = []

            for u in range(start, end):
                x_u = x_seq[u:u+1]  # [1, 1]
                y_u = y_seq[u:u+1]  # [1, 1]

                # Forward through Bayesian MLP
                mu_u, logvar_u, kl_u = model(x_u)
                # per-step Gaussian NLL
                nll_u = 0.5 * (
                    math.log(2 * math.pi)
                    + logvar_u
                    + (y_u - mu_u).pow(2) / torch.exp(logvar_u)
                )
                nll_u = nll_u.flatten(1).sum(-1).mean()  # scalar
                kl_u = kl_u.mean()  # KL already per-sample

                elbo_u = -(nll_u + args.beta * kl_u)

                nlls.append(nll_u)
                elbos.append(elbo_u)

                logs["nll"] += float(nll_u.item())
                logs["kl"] += float(kl_u.item())
                logs["elbo"] += float(elbo_u.item())
                n += 1

            nlls_t = torch.stack(nlls, dim=0)      # [L]
            elbos_t = torch.stack(elbos, dim=0)    # [L]

            # window weights based on per-step NLL
            w = weighter.compute_weights(nlls_t.detach())  # [L]
            den = torch.clamp(w.sum(), min=1e-8)
            w_norm = (w / den).to(device)

            total_elbo = (w_norm * elbos_t).sum()
            loss = -total_elbo

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

        for k in logs:
            logs[k] /= max(1, n)
        print(f"[BBB][ep {ep}] ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")

    eval_regression(model, device, args)



def train_dssm(args):
    device = args.device

    # Build full E1 stream once
    x_seq, y_seq = materialize_stream(args)
    x_seq = x_seq.to(device)
    y_seq = y_seq.to(device)
    T = x_seq.shape[0]

    model = DSSM(
        x_dim=1,
        y_dim=1,
        h_dim=args.state_dim,
        z_dim=args.z_dim,
        e_dim=getattr(args, "dssm_embed_dim", 128),
        hidden_dim=getattr(args, "dssm_mlp_dim", 128),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    W = args.window
    S = args.stride

    weighter = WindowWeighter(
        weighting=getattr(args, "weighting", "uniform"),
        recency_lambda=getattr(args, "recency_lambda", 1.0),
        surprise_alpha=getattr(args, "surprise_alpha", 1.0),
        ema_alpha=getattr(args, "ema_alpha", 0.9),
    )

    K_train = getattr(args, "K_elbo", getattr(args, "K", 1))

    for ep in range(1, args.epochs + 1):
        model.train()
        weighter.reset()

        logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        n = 0  # number of time steps contributing to logs

        for t in range(T):
            end = t + 1
            do_update = (end % S == 0) or (end == T)
            if not do_update:
                continue

            start = max(0, end - W)
            L = end - start
            if L <= 0:
                continue

            # 1) Recompute h_start using a prefix pass (no grad)
            with torch.no_grad():
                h_prefix = model.init_state(batch_size=1, device=device)
                for u in range(start):
                    x_u = x_seq[u:u+1]
                    y_u = y_seq[u:u+1]
                    # elbo_step returns updated h; we ignore losses here
                    _, _, h_prefix = model.elbo_step(
                        h_prev=h_prefix,
                        x_t=x_u,
                        y_t=y_u,
                        beta=args.beta,
                        K=K_train,
                    )

            # 2) Training pass over [start, end) with grad
            h = h_prefix
            elbos: List[torch.Tensor] = []
            nlls: List[float] = []

            for u in range(start, end):
                x_u = x_seq[u:u+1]
                y_u = y_seq[u:u+1]

                elbo_u, stats_u, h = model.elbo_step(
                    h_prev=h,
                    x_t=x_u,
                    y_t=y_u,
                    beta=args.beta,
                    K=K_train,
                )
                elbos.append(elbo_u)
                nlls.append(float(stats_u.get("nll", 0.0)))

                for k in logs:
                    logs[k] += stats_u[k]
                n += 1

            elbos_t = torch.stack(elbos, dim=0)              # [L]
            nlls_t = torch.tensor(nlls, device=device)       # [L]

            # 3) Window-weighted ELBO for this stride event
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
        print(
            f"[DSSM][ep {ep}] "
            f"ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}"
        )

    # Filtering-style eval: predict-then-update with elbo_step (no grad)
    eval_regression_stateful(model, device, args)



def train_vrnn(args):
    device = args.device

    # Full E1 stream
    x_seq, y_seq = materialize_stream(args)
    x_seq = x_seq.to(device)
    y_seq = y_seq.to(device)
    T = x_seq.shape[0]

    model = VRNN(x_dim=1, y_dim=1, h_dim=args.state_dim, z_dim=args.z_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    W = args.window
    S = args.stride

    weighter = WindowWeighter(
        weighting=getattr(args, "weighting", "uniform"),
        recency_lambda=getattr(args, "recency_lambda", 1.0),
        surprise_alpha=getattr(args, "surprise_alpha", 1.0),
        ema_alpha=getattr(args, "ema_alpha", 0.9),
    )

    K_train = getattr(args, "K_elbo", getattr(args, "K", 1))

    for ep in range(1, args.epochs + 1):
        model.train()
        weighter.reset()

        logs: Dict[str, float] = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        n = 0

        for t in range(T):
            end = t + 1
            do_update = (end % S == 0) or (end == T)
            if not do_update:
                continue

            start = max(0, end - W)
            L = end - start
            if L <= 0:
                continue

            # 1) Recompute h_start using prefix [0, start) with no grad
            with torch.no_grad():
                h_prefix = model.init_state(batch_size=1, device=device)
                for u in range(start):
                    x_u = x_seq[u:u+1]
                    y_u = y_seq[u:u+1]
                    _, _, h_prefix = model.elbo_step(
                        h_prev=h_prefix,
                        x_t=x_u,
                        y_t=y_u,
                        beta=args.beta,
                        K=K_train,
                    )

            # 2) Training pass over [start, end) with grad
            h = h_prefix
            elbos: List[torch.Tensor] = []
            nlls: List[float] = []

            for u in range(start, end):
                x_u = x_seq[u:u+1]
                y_u = y_seq[u:u+1]

                elbo_u, stats_u, h = model.elbo_step(
                    h_prev=h,
                    x_t=x_u,
                    y_t=y_u,
                    beta=args.beta,
                    K=K_train,
                )
                elbos.append(elbo_u)
                nlls.append(float(stats_u.get("nll", 0.0)))

                for k in logs:
                    logs[k] += stats_u[k]
                n += 1

            elbos_t = torch.stack(elbos, dim=0)              # [L]
            nlls_t = torch.tensor(nlls, device=device)       # [L]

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
        print(
            f"[VRNN][ep {ep}] "
            f"ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}"
        )

    eval_regression_stateful(model, device, args)



def train_deep_ensemble(args):
    device = args.device
    x_seq, y_seq = materialize_stream(args)
    x_seq = x_seq.to(device)
    y_seq = y_seq.to(device)
    T = x_seq.shape[0]

    # Base ctor: single Gaussian head [mu, logvar]
    def ctor():
        return MLP(in_dim=1, hidden=args.hidden, out_dim=2, dropout_p=args.dropout_p)

    ens = DeepEnsemble(ctor, M=args.M).to(device)
    opts = [torch.optim.Adam(m.parameters(), lr=args.lr) for m in ens.members]

    W = args.window
    S = args.stride

    weighter = WindowWeighter(
        weighting=getattr(args, "weighting", "uniform"),
        recency_lambda=getattr(args, "recency_lambda", 1.0),
        surprise_alpha=getattr(args, "surprise_alpha", 1.0),
        ema_alpha=getattr(args, "ema_alpha", 0.9),
    )

    for ep in range(1, args.epochs + 1):
        for m in ens.members:
            m.train()
        weighter.reset()

        logs = {"nll": 0.0}
        n = 0  # number of time steps

        # One optimizer step per *stride* event, like DSSM/VRNN/MC-Dropout
        for t in range(T):
            end = t + 1
            do_update = (end % S == 0) or (end == T)
            if not do_update:
                continue

            start = max(0, end - W)
            L = end - start
            if L <= 0:
                continue

            x_win = x_seq[start:end]  # [L,1]
            y_win = y_seq[start:end]  # [L,1]

            # 1) Compute per-step NLLs across ensemble (no grad) for weighting
            with torch.no_grad():
                nll_members: List[torch.Tensor] = []
                for m in ens.members:
                    yhat_m = m(x_win)                     # [L,2]
                    mu_m, logvar_m = torch.chunk(yhat_m, 2, dim=-1)
                    nll_m = 0.5 * (
                        math.log(2 * math.pi)
                        + logvar_m
                        + (y_win - mu_m).pow(2) / torch.exp(logvar_m)
                    )                                     # [L,1]
                    nll_m = nll_m.flatten(1).sum(-1)      # [L]
                    nll_members.append(nll_m)

                nll_stack = torch.stack(nll_members, dim=0)  # [M, L]
                nll_mean = nll_stack.mean(dim=0)             # [L]

                w = weighter.compute_weights(nll_mean)       # [L]
                den = torch.clamp(w.sum(), min=1e-8)
                w_norm = (w / den).to(device)                # [L]


            # 2) Optimize each ensemble member with the same window weights
            for opt in opts:
                opt.zero_grad(set_to_none=True)

            window_nll = 0.0
            for m, opt in zip(ens.members, opts):
                yhat = m(x_win)                            # [L,2]
                mu, logvar = torch.chunk(yhat, 2, dim=-1)
                nll = 0.5 * (
                    math.log(2 * math.pi)
                    + logvar
                    + (y_win - mu).pow(2) / torch.exp(logvar)
                )                                          # [L,1]
                nll = nll.flatten(1).sum(-1)               # [L]

                loss_i = (w_norm * nll).sum()              # scalar
                loss_i.backward()
                if args.grad_clip > 0:
                    nn.utils.clip_grad_norm_(m.parameters(), args.grad_clip)
                opt.step()

                window_nll += loss_i.item()

            logs["nll"] += window_nll / float(len(ens.members))
            n += L

        logs["nll"] /= max(1, n)
        print(f"[DeepEns][ep {ep}] NLL {logs['nll']:.4f}")

    eval_regression_ensemble(ens, device, args)



def train_mc_dropout(args):
    device = args.device

    # Materialize a single E1 realization (same as other baselines)
    x_seq, y_seq = materialize_stream(args)
    x_seq = x_seq.to(device)
    y_seq = y_seq.to(device)
    T = x_seq.shape[0]

    # Base network: single head that outputs [mu, logvar]
    # out_dim = 2 * y_dim = 2 since y_dim = 1
    base = MLP(
        in_dim=1,
        hidden=args.hidden,
        out_dim=2,
        dropout_p=args.dropout_p,
    ).to(device)
    model = MCDropoutNet(base, p=args.dropout_p).to(device)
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
        model.train()
        weighter.reset()

        logs: Dict[str, float] = {"nll": 0.0}
        n = 0  # # of time steps contributing to logs

        # ---- One optimizer step per *stride* event ----
        for t in range(T):
            end = t + 1
            do_update = (end % S == 0) or (end == T)
            if not do_update:
                continue

            start = max(0, end - W)
            L = end - start
            if L <= 0:
                continue

            # Collect per-step NLLs over the local window [start, end)
            nlls: List[torch.Tensor] = []
            for u in range(start, end):
                x_u = x_seq[u:u+1]  # [1, 1]
                y_u = y_seq[u:u+1]  # [1, 1]

                # Single forward pass gives concatenated [mu, logvar]
                yhat_u = model(x_u)  # [1, 2]
                mu_u, logvar_u = torch.chunk(yhat_u, 2, dim=-1)  # each [1, 1]

                # Gaussian NLL for this time-step
                nll_u = 0.5 * (
                    math.log(2 * math.pi)
                    + logvar_u
                    + (y_u - mu_u).pow(2) / torch.exp(logvar_u)
                )
                # reduce over output dim/batch -> scalar
                nll_u = nll_u.flatten(1).sum(-1).mean()  # scalar tensor
                nlls.append(nll_u)

                logs["nll"] += float(nll_u.item())
                n += 1

            nlls_t = torch.stack(nlls, dim=0)  # [L]

            # window weights (uniform / fixed_recency / surprise)
            # compute_weights can look at EMA etc. internally; we pass detached NLLs
            w = weighter.compute_weights(nlls_t.detach())  # [L]
            den = torch.clamp(w.sum(), min=1e-8)
            w_norm = w / den

            total_nll = (w_norm.to(device) * nlls_t).sum()
            loss = total_nll  # no KL term for MC-dropout MLP

            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()

        for k in logs:
            logs[k] /= max(1, n)
        print(f"[MC-Dropout][ep {ep}] NLL {logs['nll']:.4f}")

    # Evaluation still uses MC sampling and reports performance via eval_regression_mcdo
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
    """
    Evaluation for deep ensemble with Gaussian heads.
    We average the ensemble members' means and report MSE of that mean.
    """
    ens.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0
    n = 0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)

        mus = []
        for m in ens.members:
            yhat = m(x)                    # [1,2]
            mu, logvar = torch.chunk(yhat, 2, dim=-1)
            mus.append(mu)

        mu_stack = torch.stack(mus, dim=0)  # [M,1,1]
        mean = mu_stack.mean(dim=0)         # [1,1]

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

    # Use the equalized synthetic config by default when running with F5
    args = parse_args_with_config(
        p,
        default_config="configs/e1_synthetic_config.json",
    )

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
