
"""
Train baselines on a 1D streaming regression task (SyntheticE1 by default).

Supported models:
  - bbb            : Bayes-by-Backprop MLP (outputs mu, logvar), ELBO training
  - dssm           : Deterministic+Stochastic SSM (RSSM-like), per-step ELBO
  - vrnn           : Variational RNN, per-step ELBO
  - deep_ensemble  : M independently initialized MLPs, supervised MSE
  - mc_dropout     : MLP with dropout active at test time, supervised MSE
  - ttt            : Test-Time Training wrapper around MLP (train supervised MSE; optional test-time inner loop)

The script tries to import your project's SyntheticE1 dataset; if unavailable,
it falls back to a self-contained SyntheticE1 generator consistent with your spec.
"""

import argparse
import math
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader

# -----------------------------
# Dataset: SyntheticE1 (fallback)
# -----------------------------
try:
    from data.synthetic_e1 import SyntheticE1  # type: ignore
except Exception:
    class SyntheticE1(IterableDataset):
        """
        E1: time-varying mean and heteroscedastic noise.
        At each step t, draw x_t ~ Uniform[-2,2].
        y_t ~ N(mu_t(x_t), sigma_t(x_t)^2).
        We implement simple, smooth schedules for r(t), alpha(t), b(t), h(t).
        """
        def __init__(self, T=12000, sigma0=0.05, sigma1=0.15, a=2.0, sigma2=0.08, seed=0):
            super().__init__()
            self.T, self.sigma0, self.sigma1, self.a, self.sigma2 = T, sigma0, sigma1, a, sigma2
            self.rng = torch.Generator().manual_seed(seed)

        def _f(self, r, x):
            # small bank of functions; r picks which one
            if r == 0:
                return torch.sin(2.0 * x) + 0.2 * x
            elif r == 1:
                return torch.cos(1.5 * x) - 0.3 * x
            else:
                return 0.5 * x**2 - 0.3

        def __iter__(self):
            T = self.T
            for t in range(1, T + 1):
                x = (torch.rand(1, generator=self.rng) * 4.0 - 2.0)  # [-2,2]
                # smooth schedules
                alpha = 0.5 * (1 + torch.sin(torch.tensor(2 * math.pi * t / 1000.0)))
                r = (t // 2000) % 3  # switch bank every 2000
                b = 0.5 * torch.sin(torch.tensor(2 * math.pi * t / 1500.0))
                h = 0.5 * (1 + torch.sin(torch.tensor(2 * math.pi * t / 800.0)))
                # mean
                mu = (1 - alpha) * self._f(r, x) + alpha * self._f((r + 1) % 3, x) + b
                # heteroscedastic sigma(x)
                sig = self.sigma0 + self.sigma1 * torch.sigmoid(self.a * x) + self.sigma2 * h
                y = mu + sig * torch.randn_like(mu, generator=self.rng)
                yield x.view(1, 1), y.view(1, 1), torch.tensor([t], dtype=torch.long)

# -----------------------------
# Models
# -----------------------------
try:
    from bbb import BBBMLP, elbo_bbb  # type: ignore
    from deep_ensemble import DeepEnsemble  # type: ignore
    from dssm import DSSM  # type: ignore
    from mc_dropout import MCDropoutNet  # type: ignore
    from ttt import TTTWrapper  # type: ignore
    from vrnn import VRNN  # type: ignore
except Exception:
    import sys
    sys.path.append(str(Path(__file__).resolve().parent))
    from bbb import BBBMLP, elbo_bbb  # type: ignore
    from deep_ensemble import DeepEnsemble  # type: ignore
    from dssm import DSSM  # type: ignore
    from mc_dropout import MCDropoutNet  # type: ignore
    from ttt import TTTWrapper  # type: ignore
    from vrnn import VRNN  # type: ignore


class MLP(nn.Module):
    def __init__(self, in_dim=1, hidden=128, out_dim=1, dropout_p=0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x):
        return self.net(x)


# -----------------------------
# Train Loops
# -----------------------------
def train_bbb(args):
    device = args.device
    ds = SyntheticE1(T=args.T, seed=args.seed)
    loader = DataLoader(ds, batch_size=1)

    model = BBBMLP(in_dim=1, hidden=args.hidden, out_dim=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        model.train()
        logs = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}; n=0
        for x, y, t in loader:
            x, y = x.to(device), y.to(device)
            elbo, stats = elbo_bbb(model, x, y, beta=args.beta)
            loss = -elbo
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            for k in logs: logs[k] += stats[k]
            n += 1
        for k in logs: logs[k] /= max(1, n)
        print(f"[BBB][ep {ep}] ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")

    eval_regression(model, device, args)


def train_dssm(args):
    device = args.device
    ds = SyntheticE1(T=args.T, seed=args.seed)
    loader = DataLoader(ds, batch_size=1)
    model = DSSM(x_dim=1, y_dim=1, h_dim=args.state_dim, z_dim=args.z_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    h = model.init_state(1, device=device)
    for ep in range(1, args.epochs + 1):
        model.train()
        logs = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}; n=0
        for x, y, t in loader:
            x, y = x.to(device), y.to(device)
            elbo, stats, h = model.elbo_step(h, x, y, beta=args.beta)
            loss = -elbo
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            h = h.detach()
            for k in logs: logs[k] += stats[k]
            n += 1
        for k in logs: logs[k] /= max(1, n)
        print(f"[DSSM][ep {ep}] ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")

    eval_regression_stateful(model, device, args)


def train_vrnn(args):
    device = args.device
    ds = SyntheticE1(T=args.T, seed=args.seed)
    loader = DataLoader(ds, batch_size=1)
    model = VRNN(x_dim=1, y_dim=1, h_dim=args.state_dim, z_dim=args.z_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    h = model.init_state(1, device=device)
    for ep in range(1, args.epochs + 1):
        model.train()
        logs = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}; n=0
        for x, y, t in loader:
            x, y = x.to(device), y.to(device)
            elbo, stats, h = model.elbo_step(h, x, y, beta=args.beta)
            loss = -elbo
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            h = h.detach()
            for k in logs: logs[k] += stats[k]
            n += 1
        for k in logs: logs[k] /= max(1, n)
        print(f"[VRNN][ep {ep}] ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f}")

    eval_regression_stateful(model, device, args)


def train_deep_ensemble(args):
    device = args.device
    ds = SyntheticE1(T=args.T, seed=args.seed)
    loader = DataLoader(ds, batch_size=1)
    def ctor():
        return MLP(in_dim=1, hidden=args.hidden, out_dim=1, dropout_p=args.dropout_p)
    ens = DeepEnsemble(ctor, M=args.M).to(device)

    opts = [torch.optim.Adam(m.parameters(), lr=args.lr) for m in ens.members]

    for ep in range(1, args.epochs + 1):
        logs = {"mse": 0.0}; n=0
        for x, y, t in loader:
            x, y = x.to(device), y.to(device)
            preds = [m(x) for m in ens.members]
            losses = [F.mse_loss(p, y) for p in preds]
            for opt in opts: opt.zero_grad(set_to_none=True)
            for L in losses: L.backward(retain_graph=True)
            for opt in opts:
                if args.grad_clip > 0:
                    nn.utils.clip_grad_norm_(list(opt.param_groups[0]["params"]), args.grad_clip)
                opt.step()
            logs["mse"] += sum(l.item() for l in losses) / len(losses)
            n += 1
        logs["mse"] /= max(1, n)
        print(f"[DeepEns][ep {ep}] MSE {logs['mse']:.4f}")

    eval_regression_ensemble(ens, device, args)


def train_mc_dropout(args):
    device = args.device
    ds = SyntheticE1(T=args.T, seed=args.seed)
    loader = DataLoader(ds, batch_size=1)
    base = MLP(in_dim=1, hidden=args.hidden, out_dim=1, dropout_p=args.dropout_p).to(device)
    model = MCDropoutNet(base, p=args.dropout_p).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    for ep in range(1, args.epochs + 1):
        model.train()
        logs = {"mse": 0.0}; n=0
        for x, y, t in loader:
            x, y = x.to(device), y.to(device)
            yhat = model(x)
            loss = F.mse_loss(yhat, y)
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
    ds = SyntheticE1(T=args.T, seed=args.seed)
    loader = DataLoader(ds, batch_size=1)
    base = MLP(in_dim=1, hidden=args.hidden, out_dim=1, dropout_p=args.dropout_p).to(device)
    model = TTTWrapper(base, inner_steps=args.ttt_steps, lr=args.ttt_lr, weight_decay=0.0).to(device)
    opt = torch.optim.Adam(model.base.parameters(), lr=args.lr)

    # Train base normally with MSE
    for ep in range(1, args.epochs + 1):
        model.train()
        logs = {"mse": 0.0}; n=0
        for x, y, t in loader:
            x, y = x.to(device), y.to(device)
            yhat = model.base(x)
            loss = F.mse_loss(yhat, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if args.grad_clip > 0:
                nn.utils.clip_grad_norm_(model.base.parameters(), args.grad_clip)
            opt.step()
            logs["mse"] += loss.item()
            n += 1
        logs["mse"] /= max(1, n)
        print(f"[TTT(base train)][ep {ep}] MSE {logs['mse']:.4f}")

    # Evaluate with optional supervised adaptation
    eval_regression_ttt(model, device, args)


# -----------------------------
# Evaluation helpers
# -----------------------------
@torch.no_grad()
def eval_regression(model, device, args):
    model.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0; n=0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        mean, _ = model.predict(x, K=args.K)
        mse += F.mse_loss(mean, y).item()
        n += 1
    print(f"[test][BBB] MSE {mse/max(1,n):.4f}")


@torch.no_grad()
def eval_regression_stateful(model, device, args):
    model.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    h = model.init_state(1, device=device)
    mse = 0.0; n=0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        mean, _ = model.predict(h, x, K=args.K)
        mse += F.mse_loss(mean, y).item()
        # roll state with true y (filtering style) using one training-like step w/o grad
        elbo, stats, h = model.elbo_step(h, x, y, beta=args.beta)
        h = h.detach()
        n += 1
    print(f"[test][stateful] MSE {mse/max(1,n):.4f}")


@torch.no_grad()
def eval_regression_ensemble(ens, device, args):
    ens.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0; n=0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        mean, var = ens.predict(x)
        mse += F.mse_loss(mean, y).item()
        n += 1
    print(f"[test][DeepEns] MSE {mse/max(1,n):.4f}")


@torch.no_grad()
def eval_regression_mcdo(model, device, args):
    model.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0; n=0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        mean, var = model.predict(x, K=args.K)
        mse += F.mse_loss(mean, y).item()
        n += 1
    print(f"[test][MC-Dropout] MSE {mse/max(1,n):.4f}")


@torch.no_grad()
def eval_regression_ttt(model, device, args):
    model.eval()
    ds = SyntheticE1(T=1000, seed=1234)
    loader = DataLoader(ds, batch_size=1)
    mse = 0.0; n=0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)
        if args.ttt_supervised:
            yhat = model.adapt_and_predict(x, y=y, loss_fn=F.mse_loss, unsupervised=False)
        else:
            yhat = model.predict(x)
        mse += F.mse_loss(yhat, y).item()
        n += 1
    print(f"[test][TTT] MSE {mse/max(1,n):.4f}")


# -----------------------------
# Main
# -----------------------------
def main():
    p = argparse.ArgumentParser(description="Train baselines on E1.")
    p.add_argument("--model", type=str, required=True,
                   choices=["bbb", "dssm", "vrnn", "deep_ensemble", "mc_dropout", "ttt"])
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--T", type=int, default=12000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--beta", type=float, default=1.0, help="KL weight (for ELBO baselines)")
    p.add_argument("--K", type=int, default=20, help="Predictive MC samples for Bayesian/stateful models")
    p.add_argument("--hidden", type=int, default=128, help="Hidden size for MLP baselines")
    p.add_argument("--dropout_p", type=float, default=0.1, help="Dropout prob for MLP/mc_dropout")
    p.add_argument("--M", type=int, default=5, help="Ensemble size for deep ensemble")
    p.add_argument("--state_dim", type=int, default=128, help="Deterministic state size for DSSM/VRNN")
    p.add_argument("--z_dim", type=int, default=16, help="Latent z dim for DSSM/VRNN")
    # TTT
    p.add_argument("--ttt_steps", type=int, default=1, help="Inner-loop steps for TTT at test time")
    p.add_argument("--ttt_lr", type=float, default=1e-3, help="Inner-loop lr for TTT")
    p.add_argument("--ttt_supervised", action="store_true", help="Use supervised adaptation at test time (regression)")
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
