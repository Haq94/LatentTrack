"""Calibration metrics (calib.py) for a continued-training Jena checkpoint, scored with the paper's own eval
(Trainer.eval_regression_stateful) on the cleaned test stream, exactly as continue_train.py's test_score.
Writes calib_<which>.json next to the checkpoint; the plain NLL/MSE are recomputed too as a consistency check.
Run from the repo root:  python revision_2026_12/scripts/calib_jena.py --model LT_structured --seed 0
"""
import argparse, json, os, sys, tempfile, time
from pathlib import Path
import numpy as np, torch

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent)); os.chdir(REPO)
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
from calib import calib_metrics  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--which", default="best", choices=["best", "latest", "orig"])
ap.add_argument("--root", default="revision_2026_12/results/r10_continued"); ap.add_argument("--K_eval", type=int, default=100)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

d = Path(a.root) / a.model / f"seed_{a.seed}"
if a.which == "orig":
    sd = torch.load(REPO / "checkpoints" / "jena_climate" / f"seed_{a.seed}" / a.model / "model.pt", map_location="cpu", weights_only=False)
else:
    sd = torch.load(d / f"model_{a.which}.pt", map_location="cpu", weights_only=False)
state = {k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}

cfg_dir = create_jena_climate_config_json(out_dir=tempfile.mkdtemp())
tr = T.Trainer(config_path=cfg_dir, auto_gen=False, save_dir=None, data_set="jena_climate")
cfg = tr.run_cfgs[a.model]; cfg.seeds = [a.seed]; cfg.K_eval = a.K_eval; cfg.use_amp = False; cfg.use_compile = False
m = T.build_model_from_cfg(vars(cfg)); m.load_state_dict(state, strict=True)
if cfg.double: m = m.double()
torch.manual_seed(int(cfg.seed_eval)); np.random.seed(int(cfg.seed_eval))
t0 = time.time()
with torch.no_grad(): res = tr.eval_regression_stateful(m, None, eval_cfg=cfg)
nll = np.asarray(res["series__nll_pt"]).reshape(len(res["series__nll_pt"]), -1).mean(1)
mse = np.asarray(res["series__mse_pt"]).reshape(len(res["series__mse_pt"]), -1).mean(1)
out = dict(model=a.model, seed=a.seed, which=a.which, test_nll_mean=float(nll.mean()), test_mse_mean=float(mse.mean()),
           **calib_metrics(res), eval_s=time.time() - t0, K_eval=a.K_eval)
d.mkdir(parents=True, exist_ok=True); (d / f"calib_{a.which}.json").write_text(json.dumps(out, indent=1)); print(json.dumps(out))
