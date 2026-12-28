"""Does the trained model use its state, and how long does the state remember? Inference only, on the cleaned Jena
test stream with the paper's eval (Trainer.eval_regression_stateful), for continued-training checkpoints.

Ablations of the one-step predictive (the filter itself keeps running unchanged; only what the predictive is given changes):
  normal   : unchanged.
  hreset   : the predictive gets the initial state h_0 (zeros) instead of h_{t-1}: no memory at all.
  hshuffle : the predictive gets the state from a random earlier test step instead of h_{t-1}.
  zzero    : LT-Structured only. The previous latent z_{t-1} is set to 0 instead of drawn from q(z_{t-1} | h_{t-1});
             h_{t-1} still enters the transition.
  zshuffle : LT-Structured only. z_{t-1} is drawn from q(z | h) at a random earlier step's h; h_{t-1} still enters.
Memory of the state update h_t = f(h_{t-1}, x_t, y_t) (all models):
  from 50 start points in the first 20,000 test steps, the state is perturbed by 10% of its norm in a random direction
  and two copies are filtered on the same data with the same random draws. Reported: median over start points of
  ||h'_{t+k} - h_{t+k}|| / ||h'_t - h_t|| at k = 1, 6, 24, 72 steps (hours), and the same ratio for the predictive mean.
  For LT-Structured also the largest singular value of the trained z_{t-1} -> mean(z_t) block (linear transition gain).
Run from the repo root: python revision_2026_12/scripts/diag_memory.py --model LT_structured --seed 0
"""
import argparse, json, os, sys, tempfile, time
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); os.chdir(REPO)
import data.jena_climate as _jc  # noqa: E402
_orig_iter = _jc.JenaClimate.__iter__
def _clean_iter(self):
    m = torch.as_tensor(self.train_stats.mean); s = torch.as_tensor(self.train_stats.std)
    for b in _orig_iter(self):
        X = b[0]; bad = (X * s + m) <= -9000
        if bad.any(): X = torch.where(bad, (0 - m) / s, X).to(X.dtype)
        yield (X,) + tuple(b[1:])
_jc.JenaClimate.__iter__ = _clean_iter
import training.trainer as T  # noqa: E402
from utils.gen_config_jena_climate import create_jena_climate_config_json  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--which", default="best"); ap.add_argument("--root", default="revision_2026_12/results/r10_continued")
ap.add_argument("--modes", default=None); ap.add_argument("--K_eval", type=int, default=100)
a = ap.parse_args(); torch.set_num_threads(1)

d = Path(a.root) / a.model / f"seed_{a.seed}"
sd = torch.load(d / f"model_{a.which}.pt", map_location="cpu", weights_only=False)
cfg_dir = create_jena_climate_config_json(out_dir=tempfile.mkdtemp())
tr = T.Trainer(config_path=cfg_dir, auto_gen=False, save_dir=None, data_set="jena_climate")
cfg = tr.run_cfgs[a.model]; cfg.seeds = [a.seed]; cfg.K_eval = a.K_eval; cfg.use_amp = False; cfg.use_compile = False
net = T.build_model_from_cfg(vars(cfg)); net.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}, strict=True)
if cfg.double: net = net.double()
net.eval(); dt = next(net.parameters()).dtype
structured = bool(getattr(net, "structured", False)) and hasattr(net, "posterior_dist")
modes = a.modes.split(",") if a.modes else (["normal", "hreset", "hshuffle"] + (["zzero", "zshuffle"] if structured else []))
outf = d / f"diag_memory_{a.which}.json"; res = json.loads(outf.read_text()) if outf.exists() else {}

def trim(v): q = np.quantile(v, 0.99, method="higher"); return float(v[v <= q].mean())

def score(mode):
    orig_pred = net.predict; orig_post = getattr(net, "posterior_dist", None); buf = []; rng = np.random.default_rng(0)
    def pick(): return buf[int(rng.integers(0, len(buf)))] if buf else None
    def pred(h_prev, x_t, K=1):
        if mode in ("hshuffle", "zshuffle"):
            hb = pick(); buf.append(h_prev.detach().clone())
            if hb is None: hb = h_prev
        if mode == "hreset": return orig_pred(torch.zeros_like(h_prev), x_t, K=K)
        if mode == "hshuffle": return orig_pred(hb, x_t, K=K)
        if mode == "zzero":
            net.posterior_dist = lambda h: torch.distributions.Normal(torch.zeros_like(orig_post(h).loc), torch.full_like(orig_post(h).loc, 1e-6))
        if mode == "zshuffle":
            net.posterior_dist = lambda h: orig_post(hb)
        try: return orig_pred(h_prev, x_t, K=K)
        finally:
            if orig_post is not None: net.posterior_dist = orig_post
    if mode != "normal": net.predict = pred
    torch.manual_seed(int(cfg.seed_eval)); np.random.seed(int(cfg.seed_eval))
    try:
        with torch.no_grad(): o = tr.eval_regression_stateful(net, None, eval_cfg=cfg)
    finally: net.predict = orig_pred
    nll = np.asarray(o["series__nll_pt"]).reshape(len(o["series__nll_pt"]), -1).mean(1)
    mse = np.asarray(o["series__mse_pt"]).reshape(len(o["series__mse_pt"]), -1).mean(1)
    return dict(nll_mean=float(nll.mean()), nll_trim=trim(nll), nll_med=float(np.median(nll)), mse_mean=float(mse.mean()), mse_trim=trim(mse), mse_med=float(np.median(mse)))

def memory(n_starts=50, span=20000, ks=(1, 6, 24, 72)):
    ds = tr._make_dataset(cfg, split="eval", T=float("inf"), seed=int(cfg.seed_eval))
    data = []
    for t, b in enumerate(ds):
        if t >= span + max(ks) + 1: break
        data.append((torch.as_tensor(b[0]).to(dt).reshape(1, -1), torch.as_tensor(b[1]).to(dt).reshape(1, -1)))
    starts = set(np.linspace(100, span, n_starts).astype(int).tolist()); g = torch.Generator().manual_seed(1)
    rh = {k: [] for k in ks}; rm = {k: [] for k in ks}
    h = net.init_state(batch_size=1, device="cpu", double=bool(cfg.double)).to(dt)
    def step(hh, t): torch.manual_seed(10_000 + t); return net.update_state(hh, data[t][0], data[t][1], K=1, double=bool(cfg.double))
    def mean_pred(hh, t):
        torch.manual_seed(20_000 + t); mu, _ = net.predict(h_prev=hh, x_t=data[t][0].unsqueeze(1), K=20); return mu.mean(0).reshape(-1)
    with torch.no_grad():
        for t in range(span + 1):
            if t in starts:
                u = torch.randn(h.shape, generator=g, dtype=dt); dlt = 0.1 * h.norm() * u / u.norm(); d0 = float(dlt.norm())
                ha, hb = h.clone(), h + dlt; m0 = None
                for k in range(1, max(ks) + 1):
                    ma, mb = mean_pred(ha, t + k), mean_pred(hb, t + k)
                    if k == 1: m0 = float((mb - ma).norm()) + 1e-12
                    if k in rh: rh[k].append(float((hb - ha).norm()) / d0); rm[k].append(float((mb - ma).norm()) / m0)
                    ha, hb = step(ha, t + k), step(hb, t + k)
            h = step(h, t)
    out = {f"state_ratio_k{k}": float(np.median(rh[k])) for k in ks}
    out.update({f"predmean_ratio_k{k}": float(np.median(rm[k])) for k in ks if k > 1})
    if structured:
        W = None
        for mod in net.transition.modules():
            if isinstance(mod, torch.nn.Linear) and mod.in_features == net.h_dim + net.z_dim: W = mod.weight; break
        if W is not None: out["z_linear_gain"] = float(torch.linalg.svdvals(W[: net.z_dim, net.h_dim:].detach().float())[0])
    return out

for mode in modes:
    if mode in res: continue
    t0 = time.time(); res[mode] = score(mode); res[mode]["sec"] = time.time() - t0
    outf.write_text(json.dumps(res, indent=1)); print("ABL", a.model, a.seed, mode, json.dumps(res[mode]), flush=True)
if "memory" not in res:
    t0 = time.time(); res["memory"] = memory(); res["memory"]["sec"] = time.time() - t0
    outf.write_text(json.dumps(res, indent=1)); print("MEM", a.model, a.seed, json.dumps(res["memory"]), flush=True)
