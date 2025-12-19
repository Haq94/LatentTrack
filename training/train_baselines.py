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

import time
from pathlib import Path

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
from utils.checkpoint import save_single, save_ensemble

# ---------------------------------------------------------
# Helper: run dir
# ---------------------------------------------------------

def _default_run_dir(args) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    parts = [
        str(getattr(args, "model", "model")),
        f"seed{getattr(args, 'seed', 0)}",
        f"T{getattr(args, 'T', 'na')}",
    ]
    if hasattr(args, "window"):
        parts.append(f"W{args.window}")
    if hasattr(args, "stride"):
        parts.append(f"S{args.stride}")
    run_name = getattr(args, "run_name", "")
    if run_name:
        parts.append(run_name)
    parts.append(stamp)
    return Path("runs") / "baselines" / "_".join(parts)

# ---------------------------------------------------------
# Helper: checkpoint path
# ---------------------------------------------------------

def _ckpt_path(args, run_dir: Path, tag: str) -> Path:
    return run_dir / f"{getattr(args, 'model', 'model')}_{tag}.pt"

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

    # ---- checkpoint ----
    if getattr(args, "save", False):
        run_dir = Path(args.save_dir) if getattr(args, "save_dir", "") else _default_run_dir(args)
        ckpt = _ckpt_path(args, run_dir, tag="final")
        save_single(ckpt, model, opt, args=args, metrics=logs, epoch=args.epochs)
        print(f"[BBB] Saved checkpoint: {ckpt}")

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

    # ---- checkpoint ----
    if getattr(args, "save", False):
        run_dir = Path(args.save_dir) if getattr(args, "save_dir", "") else _default_run_dir(args)
        ckpt = _ckpt_path(args, run_dir, tag="final")
        save_single(
            ckpt,
            model,
            opt,
            args=args,
            metrics=logs,
            epoch=args.epochs,
            extra={"model": "dssm"},
        )
        print(f"[DSSM] Saved checkpoint: {ckpt}")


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

    # ---- checkpoint ----
    if getattr(args, "save", False):
        run_dir = Path(args.save_dir) if getattr(args, "save_dir", "") else _default_run_dir(args)
        ckpt = _ckpt_path(args, run_dir, tag="final")
        save_single(
            ckpt,
            model,
            opt,
            args=args,
            metrics=logs,      # whatever dict you aggregate across training
            epoch=args.epochs,
            extra={"model": "vrnn"},
        )
        print(f"[VRNN] Saved checkpoint: {ckpt}")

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

    # ---- checkpoint ----
    if getattr(args, "save", False):
        run_dir = Path(args.save_dir) if getattr(args, "save_dir", "") else _default_run_dir(args)
        ckpt = _ckpt_path(args, run_dir, tag="final")
        save_ensemble(ckpt, ens.members, opts, args=args, metrics=logs, epoch=args.epochs)
        print(f"[DeepEns] Saved checkpoint: {ckpt}")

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

    # ---- checkpoint ----
    if getattr(args, "save", False):
        run_dir = Path(args.save_dir) if getattr(args, "save_dir", "") else _default_run_dir(args)
        ckpt = _ckpt_path(args, run_dir, tag="final")
        save_single(
            ckpt,
            model,
            opt,
            args=args,
            metrics=logs,
            epoch=args.epochs,
            extra={
                "model": "mc_dropout",
                "dropout_p": getattr(args, "dropout_p", None),
                "mc_samples": getattr(args, "mc_samples", None),
            },
        )
        print(f"[MC-Dropout] Saved checkpoint: {ckpt}")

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
    ds = SyntheticE1(T=args.eval_T, seed=args.eval_seed)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0
    n = 0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        mean, _ = model.predict(x, K=args.eval_K)
        mse += F.mse_loss(mean, y).item()
        n += 1
    print(f"[test][BBB] MSE {mse / max(1, n):.4f}")


@torch.no_grad()
def eval_regression_stateful(model, device, args):
    """Evaluation for stateful models (VRNN, DSSM) with hidden state."""
    model.eval()
    ds = SyntheticE1(T=args.eval_T, seed=args.eval_seed)
    loader = DataLoader(ds, batch_size=1)
    h = model.init_state(1, device=device)
    mse = 0.0
    n = 0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        # Prior-only predictive
        mean, _ = model.predict(h, x, K=args.eval_K)
        mse += F.mse_loss(mean, y).item()
        # filtering update (no training-objective computations)
        if hasattr(model, "update_state"):
            # VRNN may want K=1 or K=args.eval_K; K=1 is a good default for "state update"
            h = model.update_state(h, x, y, K=1) if "K" in model.update_state.__code__.co_varnames else model.update_state(h, x, y)
            h = h.detach()
        else:
            raise RuntimeError("Stateful model missing update_state().")
        n += 1
    print(f"[test][stateful] MSE {mse / max(1, n):.4f}")


@torch.no_grad()
def eval_regression_ensemble(ens, device, args):
    """
    Evaluation for deep ensemble with Gaussian heads.
    We average the ensemble members' means and report MSE of that mean.
    """
    ens.eval()
    ds = SyntheticE1(T=args.eval_T, seed=args.eval_seed)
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
    ds = SyntheticE1(T=args.eval_T, seed=args.eval_seed)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0
    n = 0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        mean, var = model.predict(x, K=args.eval_K)
        mse += F.mse_loss(mean, y).item()
        n += 1
    print(f"[test][MC-Dropout] MSE {mse / max(1, n):.4f}")


@torch.no_grad()
def eval_regression_ttt(model, device, args):
    model.eval()
    ds = SyntheticE1(T=args.eval_T, seed=args.eval_seed)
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


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Train baselines on E1 (config-first).")

    # Optional lightweight overrides (nice for quick CLI/F5 tweaks)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--T", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)

    # Allow overriding which baseline to run (otherwise taken from config's model_name)
    p.add_argument(
        "--model",
        type=str,
        default=None,
        choices=["bbb", "dssm", "vrnn", "deep_ensemble", "mc_dropout", "ttt"],
    )

    # Saving overrides
    p.add_argument("--save", action="store_true")
    p.add_argument("--save_dir", type=str, default="")
    p.add_argument("--run_name", type=str, default="")

    # Parse args + merge JSON config
    # NOTE: parse_args_with_config injects --config automatically.
    args = parse_args_with_config(p, default_config="configs/e1_synthetic/BBB.json")

    # ---------------- normalize / bridge keys ----------------

    # Device default
    if getattr(args, "device", None) is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    # Resolve which baseline to run:
    # - CLI --model wins
    # - else use config's model_name (from per-run configs)
    if getattr(args, "model", None) is None:
        mn = getattr(args, "model_name", None)
        if mn is None:
            raise ValueError("Missing --model and config field 'model_name'.")
        lut = {
            "BBB": "bbb",
            "DSSM": "dssm",
            "VRNN": "vrnn",
            "DeepEns": "deep_ensemble",
            "MC-DO": "mc_dropout",
            "TTT": "ttt",
        }
        if mn not in lut:
            raise ValueError(f"Unknown model_name '{mn}' in config.")
        args.model = lut[mn]

    # Eval defaults
    if getattr(args, "eval_K", None) is None:
        args.eval_K = int(getattr(args, "K"))
    args.window = int(getattr(args, "window"))
    args.stride = int(getattr(args, "stride"))

    # ---- Model hyperparam bridging from gen_config naming -> trainer naming ----

    # Deep ensemble: M_ens / hidden_ens -> M / hidden
    if getattr(args, "M", None) is None and getattr(args, "M_ens", None) is not None:
        args.M = int(args.M_ens)
    if getattr(args, "hidden", None) is None and getattr(args, "hidden_ens", None) is not None:
        args.hidden = int(args.hidden_ens)

    # MC Dropout: hidden_mcdo -> hidden
    if getattr(args, "hidden", None) is None and getattr(args, "hidden_mcdo", None) is not None:
        args.hidden = int(args.hidden_mcdo)

    # TTT: hidden_ttt -> hidden
    if getattr(args, "hidden", None) is None and getattr(args, "hidden_ttt", None) is not None:
        args.hidden = int(args.hidden_ttt)

    # VRNN aliases (if present in config)
    if getattr(args, "z_dim", None) is None and getattr(args, "vrnn_latent_dim", None) is not None:
        args.z_dim = int(args.vrnn_latent_dim)
    if getattr(args, "state_dim", None) is None and getattr(args, "vrnn_hidden_dim", None) is not None:
        args.state_dim = int(args.vrnn_hidden_dim)

    # DSSM aliases (if present in config)
    if getattr(args, "embed_dim", None) is None and getattr(args, "dssm_embed_dim", None) is not None:
        args.embed_dim = int(args.dssm_embed_dim)
    if getattr(args, "mlp_dim", None) is None and getattr(args, "dssm_mlp_dim", None) is not None:
        args.mlp_dim = int(args.dssm_mlp_dim)

    # Seed
    if getattr(args, "seed", None) is not None:
        torch.manual_seed(int(args.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed))

    # Quick run summary (super helpful when debugging)
    print(f"[cfg] {getattr(args, 'config', '')}")
    print(
        f"[run] model={args.model} seed={args.seed} device={args.device} "
        f"T={args.T} epochs={args.epochs} window={args.window} stride={args.stride} "
        f"K={args.K} eval_K={args.eval_K} save={getattr(args,'save',False)}"
    )

    # ---------------- dispatch ----------------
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
