"""Online-gradient (OGD) baselines for the LT dataset comparison.  NEW CODE (mine), not Haq's.

Model: his models.predictor_template (heteroscedastic Gaussian MLP, x -> (mu, logvar)), with
inputs [x_t, last L revealed targets], hidden width chosen so total parameters match
LT-Structured (~19.7k).  It has no latent state; adaptation is by gradient steps only.

Protocol (same streams as LT/DSSM, via his JenaClimate streaming code through CsvStream):
  1. Pretrain on the first 85% of the train split with his *static-baseline* protocol:
     Adam, lr from common.json, epochs from common.json, trailing window_static=256 every
     stride_static=32 steps, his WindowWeighter(fixed_recency, lambda=0.9), grad clip 1.0.
  2. Select the online optimiser/step size on the last 15% of the train split, run online
     (predict, then one gradient step on the revealed point), by trimmed (top-1%) mean NLL.
     Grid: SGD and Adam x lr in {1e-4, 3e-4, 1e-3, 3e-3, 1e-2}.  "Static" = no online step.
  3. Test: continue online through the eval split (predict-then-update), same as LT's
     predict-then-filter loop.  The OGD model enters the test split with its lag buffer and
     weights carried over from the validation stream (LT starts the test split from its
     initial state), which if anything favours OGD.
Metrics use his utils.metrics (moment_match, mixture_nll_per_point) with K=1, raw target units.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_faithful import FaithfulTrainer, write_configs, SRC  # noqa: E402

from models.predictor_template import predictor_template  # noqa: E402  (his)
from utils.weights import WindowWeighter  # noqa: E402  (his)
from utils.metrics import moment_match, mixture_nll_per_point  # noqa: E402  (his)
from utils.general import _seed_all  # noqa: E402  (his)

LOG2PI = math.log(2 * math.pi)
LV_MIN, LV_MAX = -16.0, 6.0  # same clamp as his LatentTrack
LAGS = 8
GRID = [(o, lr) for o in ("sgd", "adam") for lr in (1e-4, 3e-4, 1e-3, 3e-3, 1e-2)]


def nll(mu, lv, y):
    lv = lv.clamp(LV_MIN, LV_MAX)
    return 0.5 * (LOG2PI + lv + (y - mu) ** 2 / torch.exp(lv))


def width_for(target: int, din: int) -> int:
    best = min(range(8, 400), key=lambda h: abs((din * h + h) + (h * h + h) + (2 * h + 2) - target))
    return best


def lagged(y_std: np.ndarray, prev: np.ndarray) -> np.ndarray:
    """Row t holds the L targets revealed before step t (most recent first). prev seeds the start."""
    if LAGS == 0:
        return np.zeros((len(y_std), 0))
    full = np.concatenate([prev, y_std])
    T = len(y_std)
    out = np.stack([full[len(prev) + t - LAGS: len(prev) + t][::-1] for t in range(T)])
    return out


INNER = 1  # gradient steps per revealed point (--inner)
FAMS = {"sgd", "adam"}


def run_online(model, opt, X, Y):
    """Predict-then-update over a stream. X:(T,Din) Y:(T,) standardised. Returns mu, lv arrays."""
    mus, lvs = np.empty(len(Y)), np.empty(len(Y))
    for t in range(len(Y)):
        x = X[t:t + 1]
        out = model(x)
        mu, lv = out[:, 0], out[:, 1].clamp(LV_MIN, LV_MAX)
        mus[t], lvs[t] = float(mu), float(lv)
        if opt is not None:
            for i in range(INNER):
                if i > 0:
                    out = model(x); mu, lv = out[:, 0], out[:, 1].clamp(LV_MIN, LV_MAX)
                loss = nll(mu, lv, Y[t:t + 1]).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], 1.0)
                opt.step()
    return mus, lvs


def trimmed_mean(v, q=0.99):
    v = np.asarray(v)
    return float(v[v <= np.quantile(v, q)].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--lags", type=int, default=8, help="0 = same inputs as LT/DSSM (x only)")
    ap.add_argument("--raw_y", action="store_true", help="do not standardise the target (as the paper's models)")
    ap.add_argument("--head", action="store_true", help="online steps update only the output layer")
    ap.add_argument("--inner", type=int, default=1, help="gradient steps per revealed point")
    ap.add_argument("--hidden", type=int, default=0, help="override the MLP width (e.g. 9 = LT-Structured's generated predictor, 236 weights)")
    ap.add_argument("--families", default="sgd,adam", help="online optimisers to select over")
    args = ap.parse_args()
    global LAGS
    LAGS = args.lags
    global INNER, FAMS
    INNER = args.inner; FAMS = set(args.families.split(","))
    torch.set_num_threads(1)

    variant = f"L{args.lags}" + ("_head" if args.head else "") + ("_rawy" if args.raw_y else "") + (f"_in{args.inner}" if args.inner > 1 else "") + (f"_h{args.hidden}" if args.hidden else "")
    cfg_dir = write_configs(args.ds, args.seed, HERE / "configs" / args.ds / f"OGD_{variant}_s{args.seed}")  # one folder per variant: parallel runs must not share it
    tr = FaithfulTrainer(config_path=cfg_dir, model_list=["DSSM"], auto_gen=False, save_dir=None, data_set=args.ds)
    cfg = tr.run_cfgs["DSSM"]  # only used for the shared data/train/eval fields
    xs_tr, ys_tr = tr.materialize_stream(cfg, T=float("inf"), seed=0, split="train")
    xs_te, ys_te = tr.materialize_stream(cfg, T=float("inf"), seed=0, split="eval")
    xs_tr, ys_tr = xs_tr[:, 0].double().numpy(), ys_tr[:, 0, 0].double().numpy()
    xs_te, ys_te = xs_te[:, 0].double().numpy(), ys_te[:, 0, 0].double().numpy()

    n_fit = int(0.85 * len(ys_tr))
    ym, ys = (0.0, 1.0) if args.raw_y else (ys_tr[:n_fit].mean(), ys_tr[:n_fit].std())
    z = lambda v: (v - ym) / ys  # noqa: E731
    y_all = np.concatenate([z(ys_tr), z(ys_te)])
    lag_all = lagged(y_all, np.zeros(LAGS))
    X_all = np.concatenate([np.concatenate([xs_tr, xs_te]), lag_all], 1)
    T_tr = len(ys_tr)
    Xfit, Yfit = X_all[:n_fit], y_all[:n_fit]
    Xval, Yval = X_all[n_fit:T_tr], y_all[n_fit:T_tr]
    Xte, Yte = X_all[T_tr:], y_all[T_tr:]
    tt = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731

    din = X_all.shape[1]
    H = args.hidden if args.hidden else width_for(19701, din)

    def fresh():
        _seed_all(args.seed)
        return predictor_template(x_dim=din, y_dim=1, hidden_dim=H).float()

    # ---------- 1) pretrain (his static protocol) ----------
    t0 = time.time()
    model = fresh()
    opt = torch.optim.Adam(model.parameters(), lr=float(cfg.lr))
    W, S = int(cfg.window_static), int(cfg.stride_static)
    weighter = WindowWeighter(weighting=cfg.weighting, recency_lambda=cfg.recency_lambda,
                              surprise_alpha=cfg.surprise_alpha, ema_alpha=cfg.ema_alpha, double=False)
    Xf, Yf = tt(Xfit), tt(Yfit)
    wins = tr.make_update_windows(T=len(Yf), window=W, stride=S)
    for ep in range(int(cfg.epochs)):
        weighter.reset()
        for (a, b) in wins:
            out = model(Xf[a:b])
            nv = nll(out[:, 0], out[:, 1], Yf[a:b])
            w = weighter.compute_weights(nv.detach())
            loss = (w * nv).sum() / w.sum().clamp_min(1e-8)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), float(cfg.grad_clip))
            opt.step()
    base_state = {k: v.clone() for k, v in model.state_dict().items()}
    t_pre = time.time() - t0

    def make(opt_name, lr):
        m = fresh()
        m.load_state_dict(base_state)
        if opt_name == "static":
            return m, None
        ps = list(m[-1].parameters()) if args.head else list(m.parameters())
        if args.head:
            for q in m[:-1].parameters(): q.requires_grad_(False)
        o = torch.optim.SGD(ps, lr=lr) if opt_name == "sgd" else torch.optim.Adam(ps, lr=lr)
        return m, o

    # ---------- 2) select online optimiser on validation ----------
    val = {}
    for (o, lr) in [("static", 0.0)] + [g for g in GRID if g[0] in FAMS]:
        m, op = make(o, lr)
        mu, lv = run_online(m, op, tt(Xval), tt(Yval))
        nv = 0.5 * (LOG2PI + lv + (Yval - mu) ** 2 / np.exp(lv)) + math.log(ys)  # raw units
        val[f"{o}_{lr:g}"] = trimmed_mean(nv) if np.all(np.isfinite(nv)) else float("inf")
    best = {}
    for fam in [f for f in ("sgd", "adam") if f in FAMS]:
        k = min((k for k in val if k.startswith(fam)), key=lambda k: val[k])
        best[fam] = (fam, float(k.split("_")[1]))
    best["static"] = ("static", 0.0)

    # ---------- 3) test: carry over through validation, then online on eval split ----------
    res_root = HERE / "results" / args.ds
    summ = dict(ds=args.ds, seed=args.seed, hidden=H, din=din, lags=LAGS, raw_y=bool(args.raw_y), head=bool(args.head), val_trimmed_nll=val,
                params=sum(p.numel() for p in fresh().parameters()), pretrain_s=t_pre)
    for name, (o, lr) in best.items():
        m, op = make(o, lr)
        run_online(m, op, tt(Xval), tt(Yval))  # adapt through the validation stream first
        mu, lv = run_online(m, op, tt(Xte), tt(Yte))
        mu_raw = torch.tensor(mu * ys + ym).view(-1, 1, 1, 1).permute(1, 0, 2, 3)  # (K=1,T,N_t,D)
        var_raw = torch.tensor(np.exp(lv) * ys ** 2).view(-1, 1, 1, 1).permute(1, 0, 2, 3)
        y_raw = torch.tensor(ys_te).view(-1, 1, 1)
        mse_pt, nll_pt, mean_T, vtot_T = [], [], [], []
        for t in range(len(ys_te)):
            ms, vs = mu_raw[:, t], var_raw[:, t]  # (1,N_t,D)
            mean, vtot, _, _ = moment_match(ms, vs)
            mse_pt.append(float((mean - y_raw[t]).pow(2).mean()))
            nll_pt.append(float(mixture_nll_per_point(y_raw[t], ms, vs).mean()))
            mean_T.append(float(mean.mean()))
            vtot_T.append(float(vtot.mean()))
        tag = {"static": "Static-MLP", "sgd": "OGD-SGD", "adam": "OGD-Adam"}[name] + ("-x" if LAGS == 0 else "")
        if args.head and name != "static": tag += "-head"
        if args.raw_y: tag += "-rawy"
        if args.inner > 1: tag += f"-in{args.inner}"
        if args.hidden: tag += f"-h{args.hidden}"
        if args.inner > 1 and name == "static": continue  # identical to the inner=1 static run
        if args.head and name == "static": continue  # identical to the full-model static run
        out_dir = res_root / f"{tag}_s{args.seed}"
        out_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_dir / "test_metrics.npz",
                            series__mse_pt=np.array(mse_pt)[:, None], series__nll_pt=np.array(nll_pt)[:, None],
                            series__mean=np.array(mean_T)[:, None, None], series__var_tot=np.array(vtot_T)[:, None, None],
                            series__y=ys_te[:, None, None], mse=np.mean(mse_pt), nll_pt=np.mean(nll_pt))
        s = dict(summ, model=tag, opt=o, lr=lr, mse=float(np.mean(mse_pt)), nll_pt=float(np.mean(nll_pt)))
        (out_dir / "summary.json").write_text(json.dumps(s, indent=2))
        print("[ogd]", tag, o, lr, "MSE %.4f NLL %.4f" % (s["mse"], s["nll_pt"]))


if __name__ == "__main__":
    main()
