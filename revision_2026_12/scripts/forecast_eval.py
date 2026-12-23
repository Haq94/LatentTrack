"""Multi-step forecasting evaluation of trained stateful models (LT, DSSM), evaluation only.

At evaluation step s the model has filtered (x, y) up to s-1 (state h_{s-1}), exactly as in the
one-step evaluation. From there we forecast the targets at steps s, s+1, ..., s+H-1 with NO new
observations: K sample paths start from h_{s-1}; at each future step every path predicts with the
model's own predict(), draws y from that predictive, and updates its own state with that draw
(ancestral sampling). Covariates are held at x_s, the last ones available at forecast time.
Horizon h scores the forecast of the target at step s+h-1 (h=1 is the usual one-step prediction).
Saved per forecast origin and horizon: mixture mean, total variance and exact mixture NLL.
Model, data stream and checkpoints are Haq's own; nothing is retrained.
"""
import argparse, json, math, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch

ap = argparse.ArgumentParser()
ap.add_argument("--run_dir", required=True, help="folder holding model.pt and run_cfg.json")
ap.add_argument("--src", default="faithful", choices=["faithful", "jena"])
ap.add_argument("--out", required=True)
ap.add_argument("--H", type=int, default=24)
ap.add_argument("--horizons", default="1,6,24")
ap.add_argument("--stride", type=int, default=6)
ap.add_argument("--K", type=int, default=100)
ap.add_argument("--gated", action="store_true", help="checkpoint uses the gated residual transition (revision_2026_12/richer_transition)")
ap.add_argument("--clean", action="store_true", help="Jena: set the -9999 wind error codes to 0 before standardisation (inference only)")
ap.add_argument("--mode", default="latent", choices=["latent", "pseudo_obs"], help="latent: LT h-step predictive (transition iterated, no observations); pseudo_obs: old rollout feeding sampled y back")
a = ap.parse_args()
hs = [int(v) for v in a.horizons.split(",")]
if a.src == "jena":
    REPO = Path("/home/user/r3/lt_repo"); sys.path.insert(0, str(REPO)); import os; os.chdir(REPO)
    from training.trainer import Trainer as Tr
    if a.gated:
        sys.path.insert(0, "/home/claude/latenttrack/revision_2026_12/richer_transition"); import transition; transition.install()
    if a.clean:
        import data.jena_climate as _jc
        _oi = _jc.JenaClimate.__iter__
        def _ci(self):  # same cleaning as eval_clean.py / reproduce_jena.py
            m = torch.as_tensor(self.train_stats.mean); sd_ = torch.as_tensor(self.train_stats.std)
            for b in _oi(self):
                X_ = b[0]; bad = (X_ * sd_ + m) <= -9000
                if bad.any(): X_ = torch.where(bad, (0 - m) / sd_, X_).to(X_.dtype); _ci.n += int(bad.sum())
                yield (X_,) + tuple(b[1:])
        _ci.n = 0; _jc.JenaClimate.__iter__ = _ci
else:
    sys.path.insert(0, "/home/user/campaign/code/lt_faithful")
    from run_faithful import FaithfulTrainer as Tr  # noqa
from utils.model_builders import build_model_from_cfg

d = Path(a.run_dir)
cfg = json.loads((d / "run_cfg.json").read_text().replace("Infinity", "1e999").replace("NaN", "null"))
cfg = SimpleNamespace(**cfg)
sd = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
model = build_model_from_cfg(vars(cfg))
model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}, strict=False)
dt = torch.float64 if cfg.double else torch.float32
model = model.to(dt).eval()
tr = Tr.__new__(Tr); tr.exp_name = cfg.experiment
ds = tr._make_dataset(cfg, split="eval", T=float("inf"), seed=int(cfg.seed_eval))
X, Y = [], []
for b in ds:
    X.append(torch.as_tensor(b[0]).to(dt).reshape(1, -1)); Y.append(torch.as_tensor(b[1]).to(dt).reshape(1, -1))
T = len(Y); print("steps", T, "cleaned", getattr(getattr(sys.modules.get("data.jena_climate"), "JenaClimate", None).__iter__, "n", None) if a.src == "jena" else "", flush=True)
torch.manual_seed(int(cfg.seed_eval)); np.random.seed(int(cfg.seed_eval))

def rep_state(h, K):
    return h.repeat(1, K, 1) if h.dim() == 3 else h.repeat(K, 1)

origins = list(range(1, T - a.H + 1, a.stride))
res = {h: {"mean": [], "var": [], "nll": [], "y": []} for h in hs}
t0 = time.time()
with torch.no_grad():
    h = model.init_state(batch_size=1, device="cpu", double=bool(cfg.double)).to(dt)
    oi = 0
    for s in range(T):
        if oi < len(origins) and s == origins[oi]:
            oi += 1
            hk = rep_state(h, a.K); xk = X[s].reshape(1, 1, -1).repeat(a.K, 1, 1)
            if a.mode == "latent":
                # p(y_{s+j-1} | data to s-1) = E_{z_{s-1} ~ q(.|h_{s-1})} E_{z_s..z_{s+j-1} ~ prod p(z_i | h_{s-1}, z_{i-1})} N(y; f_{theta(z)}(x_s))
                assert getattr(model, "structured", False), "latent mode needs LT-Structured"
                hb = h.squeeze(0) if h.dim() == 3 else h
                hb = hb.expand(a.K, -1)
                z = model.posterior_dist(h).rsample((a.K,)).reshape(a.K, -1)
                for j in range(1, a.H + 1):
                    m_t, lv_t = model.transition(hb, z); z = m_t + torch.exp(0.5 * lv_t) * torch.randn_like(m_t)
                    if j in res:
                        theta = model.hyper(z); xr = X[s].reshape(1, -1).expand(a.K, -1)
                        mu, lv = (model._apply_lt_head if model.lt_head_only else model._apply_lt_full)(xr, theta)
                        mu = mu.reshape(a.K); var = lv.exp().reshape(a.K).clamp_min(1e-12)
                        y = Y[s + j - 1].reshape(()); m = mu.mean(); vt = var.mean() + mu.var(unbiased=False)
                        lp = -0.5 * (torch.log(2 * math.pi * var) + (y - mu) ** 2 / var)
                        nll = -(torch.logsumexp(lp, 0) - math.log(a.K))
                        for k, v in (("mean", m), ("var", vt), ("nll", nll), ("y", y)): res[j][k].append(float(v))
                h = model.update_state(h, X[s].reshape(1, 1, -1), Y[s].reshape(1, 1, -1)); continue
            for j in range(1, a.H + 1):
                mu, lv = model.predict(hk, xk, K=1)          # (1, K, 1)
                mu = mu.reshape(a.K); var = lv.exp().reshape(a.K).clamp_min(1e-12)
                if j in res:
                    y = Y[s + j - 1].reshape(()); m = mu.mean(); vt = var.mean() + mu.var(unbiased=False)
                    lp = -0.5 * (torch.log(2 * math.pi * var) + (y - mu) ** 2 / var)
                    nll = -(torch.logsumexp(lp, 0) - math.log(a.K))
                    for k, v in (("mean", m), ("var", vt), ("nll", nll), ("y", y)): res[j][k].append(float(v))
                if j < a.H:
                    ys = (mu + var.sqrt() * torch.randn_like(mu)).reshape(a.K, 1, 1)
                    hk = model.update_state(hk, xk, ys)
        h = model.update_state(h, X[s].reshape(1, 1, -1), Y[s].reshape(1, 1, -1))
        if s % 2000 == 0: print(s, f"{time.time()-t0:.0f}s", flush=True)
out = {f"h{h}__{k}": np.array(v) for h, r in res.items() for k, v in r.items()}
out["origins"] = np.array(origins); out["y_all"] = torch.cat(Y).numpy().ravel()
Path(a.out).parent.mkdir(parents=True, exist_ok=True); np.savez_compressed(a.out, **out)
print("done", a.out, f"{time.time()-t0:.0f}s")
