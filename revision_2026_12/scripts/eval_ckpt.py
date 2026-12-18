"""Evaluate one of Haq's saved Jena checkpoints with his own eval (Trainer.eval_regression_stateful).
Nothing of his is modified: we import his repo copy, build the model with his builder from the
run_cfg.json saved next to the checkpoint, load model_state, and call his eval."""
import argparse, json, sys, math
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
REPO = Path("/home/user/r3/lt_repo"); sys.path.insert(0, str(REPO))
import os; os.chdir(REPO)
from training.trainer import Trainer
from utils.model_builders import build_model_from_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt_dir", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--T_eval", type=float, default=float("inf"))
ap.add_argument("--K", type=int, default=None)
a = ap.parse_args()
d = Path(a.ckpt_dir)
cfg = json.loads((d / "run_cfg.json").read_text().replace("Infinity", "1e999").replace("NaN", "null"))
cfg["T_eval"] = a.T_eval
if a.K: cfg["K_eval"] = a.K
cfg = SimpleNamespace(**cfg)
sd = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
state = {k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}
model = build_model_from_cfg(vars(cfg))
missing, unexpected = model.load_state_dict(state, strict=False)
print("missing", missing, "unexpected", unexpected)
if cfg.double: model = model.double()
tr = Trainer.__new__(Trainer); tr.exp_name = cfg.experiment
torch.manual_seed(int(cfg.seed_eval)); np.random.seed(int(cfg.seed_eval))
fn = tr.eval_regression_stateful if cfg.model_name in ("LT", "DSSM", "VRNN") else tr.eval_regression_static
with torch.no_grad():
    out = fn(model, Path(a.out), eval_cfg=cfg)
print(json.dumps({k: out[k] for k in ("mse", "nll_pt", "cov1", "cov2")}))
