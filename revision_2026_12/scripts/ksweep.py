"""Accuracy against the number of latent samples K used for the predictive, on cleaned Jena.
Same evaluation as reproduce_jena.py eval-one (paper's Trainer.eval_regression_stateful, configs rebuilt from the
config generator, error codes set to 0), with K_eval overridden. Writes per-seed trimmed/mean/median NLL and MSE.
Run from the repo root:  python revision_2026_12/scripts/ksweep.py --model LT_structured --Ks 1,5,10"""
import argparse, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO)); os.chdir(REPO)
torch.set_num_threads(1)
import reproduce_jena as RJ  # noqa: E402
import data.jena_climate as jc  # noqa: E402
_oi = jc.JenaClimate.__iter__
def _ci(self):
    m = torch.as_tensor(self.train_stats.mean); s = torch.as_tensor(self.train_stats.std)
    for b in _oi(self):
        X = b[0]; bad = (X * s + m) <= RJ.SENTINEL
        if bad.any(): X = torch.where(bad, (0 - m) / s, X).to(X.dtype)
        yield (X,) + tuple(b[1:])
jc.JenaClimate.__iter__ = _ci
from training.trainer import Trainer  # noqa: E402
from utils.model_builders import build_model_from_cfg  # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--Ks", default="1,5,10")
ap.add_argument("--seeds", default=",".join(map(str, RJ.SEEDS))); ap.add_argument("--out", default="revision_2026_12/results/r9_ksweep")
a = ap.parse_args()
def trim(x): q = np.quantile(x, 0.99, method="higher"); return float(x[x <= q].mean())
base = RJ.generated_run_cfgs()[a.model]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
f = out / f"{a.model}.json"; res = json.loads(f.read_text()) if f.exists() else {}
for s in [int(v) for v in a.seeds.split(",")]:
    for K in [int(v) for v in a.Ks.split(",")]:
        key = f"{s}_K{K}"
        if key in res: continue
        cfg = dict(base); cfg["run_seed"] = s; cfg["K_eval"] = K; cfg = SimpleNamespace(**cfg)
        sd = torch.load(REPO / "checkpoints/jena_climate" / f"seed_{s}" / a.model / "model.pt", map_location="cpu", weights_only=False)
        net = build_model_from_cfg(vars(cfg)); net.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}, strict=True)
        if cfg.double: net = net.double()
        tr = Trainer.__new__(Trainer); tr.exp_name = cfg.experiment
        torch.manual_seed(int(cfg.seed_eval)); np.random.seed(int(cfg.seed_eval)); t0 = time.time()
        with torch.no_grad(): o = tr.eval_regression_stateful(net, None, eval_cfg=cfg)
        nll = np.asarray(o["series__nll_pt"]).reshape(len(o["series__nll_pt"]), -1).mean(1)
        mse = np.asarray(o["series__mse_pt"]).reshape(len(o["series__mse_pt"]), -1).mean(1)
        res[key] = dict(seed=s, K=K, nll_trim=trim(nll), nll_mean=float(nll.mean()), nll_med=float(np.median(nll)),
                        mse_trim=trim(mse), mse_mean=float(mse.mean()), mse_med=float(np.median(mse)), sec=time.time() - t0)
        f.write_text(json.dumps(res, indent=1)); print("KSWEEP", a.model, key, res[key], flush=True)
