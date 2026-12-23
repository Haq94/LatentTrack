"""Train one Jena LT-Structured seed from scratch with the paper's trainer and generated config, either with the
paper's transition (--arch paper, a CPU control for the GPU-trained checkpoint) or the gated residual transition
(--arch gated). Evaluation at the end uses the cleaned stream (wind error codes set to 0).
Differences from the original runs: CPU, float32, no bf16 autocast, no torch.compile.
Run from the repo root:  python revision_2026_12/richer_transition/train_one.py --arch gated --seed 600"""
import argparse, os, sys, tempfile
from pathlib import Path
import torch
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO)); sys.path.insert(0, str(Path(__file__).resolve().parent)); os.chdir(REPO)
ap = argparse.ArgumentParser(); ap.add_argument("--arch", choices=["paper", "gated"], required=True); ap.add_argument("--seed", type=int, default=600)
ap.add_argument("--out", default="revision_2026_12/richer_transition/runs")
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
if a.arch == "gated":
    import transition; transition.install()
import data.jena_climate as jc
SENT = -9000.0; _oi = jc.JenaClimate.__iter__
def _ci(self):
    m = torch.as_tensor(self.train_stats.mean); s = torch.as_tensor(self.train_stats.std)
    for b in _oi(self):
        X = b[0]; bad = (X * s + m) <= SENT
        if bad.any(): X = torch.where(bad, (0 - m) / s, X).to(X.dtype)
        yield (X,) + tuple(b[1:])
jc.JenaClimate.__iter__ = _ci  # the training split has no error codes; this only changes the evaluation stream
from training.trainer import Trainer
from utils.gen_config_jena_climate import create_jena_climate_config_json
cfg_dir = create_jena_climate_config_json(out_dir=tempfile.mkdtemp())
tr = Trainer(config_path=cfg_dir, auto_gen=False, save_dir=str(Path(a.out) / a.arch), data_set="jena_climate")
for k in list(tr.run_cfgs):
    if k != "LT_structured": del tr.run_cfgs[k]
cfg = tr.run_cfgs["LT_structured"]; cfg.seeds = [a.seed]; cfg.use_amp = False; cfg.use_compile = False
tr.train_stateful("LT_structured")
