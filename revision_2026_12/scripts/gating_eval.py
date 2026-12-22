"""Inference-only innovation gating for Haq's Jena checkpoints (no retraining).
Replicates Trainer.eval_regression_stateful (same RNG order, his predict / update_state / metrics) and adds:
  --gate THR : skip the state update at step t when the normalised innovation (y_t - mean_t)^2 / var_t
               exceeds THR (chi-square, 1 dof: 6.63 = 99%, 10.83 = 99.9%); the state then stays h_{t-1}.
  --xgate Z  : covariate gating: any standardised covariate with |x| > Z is replaced by its last accepted value
               before predicting and updating (hold-last-value), a standard input-side outlier gate.
"""
import argparse, json, sys, os
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
REPO = Path("/home/user/r3/lt_repo"); sys.path.insert(0, str(REPO)); os.chdir(REPO)
from training.trainer import Trainer
from utils.model_builders import build_model_from_cfg
from utils.metrics import moment_match, mixture_nll_per_point
ap = argparse.ArgumentParser(); ap.add_argument("--ckpt_dir", required=True); ap.add_argument("--gate", type=float, default=0.0)
ap.add_argument("--xgate", type=float, default=0.0); ap.add_argument("--out", required=True); a = ap.parse_args()
d = Path(a.ckpt_dir); cfg = SimpleNamespace(**json.loads((d / "run_cfg.json").read_text().replace("Infinity", "1e999").replace("NaN", "null")))
sd = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
model = build_model_from_cfg(vars(cfg)); model.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}, strict=False)
if cfg.double: model = model.double()
model.eval(); tr = Trainer.__new__(Trainer); tr.exp_name = cfg.experiment
torch.manual_seed(int(cfg.seed_eval)); np.random.seed(int(cfg.seed_eval))
ds = tr._make_dataset(cfg, split="eval", T=float("inf"), seed=int(cfg.seed_eval))
nll_T, mse_T, gated, xg = [], [], 0, 0
with torch.no_grad():
    h = model.init_state(batch_size=1, device="cpu", double=bool(cfg.double)); x_last = None
    for b in ds:
        x = torch.as_tensor(b[0]).reshape(1, 1, -1); y = torch.as_tensor(b[1]).reshape(1, 1, -1)
        if cfg.double: x, y = x.double(), y.double()
        if a.xgate > 0:
            bad = x.abs() > a.xgate
            if bad.any() and x_last is not None: x = torch.where(bad, x_last, x); xg += 1
            x_last = x.clone()
        mu, lv = model.predict(h_prev=h, x_t=x, K=cfg.K_eval)
        mu = mu.reshape(cfg.K_eval, 1, -1); var = torch.exp(lv.reshape(cfg.K_eval, 1, -1)).clamp_min(1e-12)
        mean, vt, _, _ = moment_match(mu, var); yy = y[0]
        nll_T.append(float(mixture_nll_per_point(yy, mu, var).mean())); mse_T.append(float((mean - yy).pow(2).mean()))
        if a.gate > 0 and float(((yy - mean) ** 2 / vt).max()) > a.gate: gated += 1; continue
        h = model.update_state(h, x, y)
n = np.array(nll_T); m = np.array(mse_T)
def trim(v): q = np.quantile(v, 0.99, method="higher"); return float(v[v <= q].mean())
out = dict(ckpt=str(d), gate=a.gate, xgate=a.xgate, steps=len(n), gated_updates=gated, xgated_steps=xg,
           nll_mean=float(n.mean()), nll_trim=trim(n), nll_med=float(np.median(n)), mse_mean=float(m.mean()), mse_trim=trim(m), mse_med=float(np.median(m)),
           nll_max=float(n.max()), argmax=int(n.argmax()))
Path(a.out).parent.mkdir(parents=True, exist_ok=True); Path(a.out).write_text(json.dumps(out, indent=1)); print(json.dumps(out))
