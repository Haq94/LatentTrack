"""Underfit check: continue training one saved Jena checkpoint with the paper's own trainer and config.

Uses training.trainer.Trainer.train_stateful unchanged, one epoch per call, starting from the saved model and
Adam state (checkpoints/jena_climate/seed_<s>/<model>/model.pt). The KL weight is held at its final value
(beta_max, the warm-up already ran in the original 6 epochs). After every epoch the trainer's own evaluation
runs on the cleaned evaluation stream (wind error codes set to 0, as reproduce_jena.py does).
Differences from the original run: CPU in float32 without bf16 autocast or torch.compile.

Run from the repo root:  python revision_2026_12/scripts/continue_train.py --seed 600 --model LT_structured --epochs 12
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
ap.add_argument("--seed", type=int, default=600); ap.add_argument("--model", default="LT_structured")
ap.add_argument("--epochs", type=int, default=12); ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--out", default="revision_2026_12/results/r9_underfit")
ap.add_argument("--K_eval", type=int, default=100)
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))

ck = REPO / "checkpoints" / "jena_climate" / f"seed_{a.seed}" / a.model / "model.pt"
sd = torch.load(ck, map_location="cpu", weights_only=False)
STATE = {"model": {k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}, "opt": sd["optimizer_state"]}

_build = T.build_model_from_cfg
def build_from_state(cfg):
    m = _build(cfg); missing, unexpected = m.load_state_dict(STATE["model"], strict=True), None; return m
T.build_model_from_cfg = build_from_state

_Adam = torch.optim.Adam
class AdamFromState(_Adam):
    def __init__(self, params, **kw):
        super().__init__(params, **kw); self.load_state_dict(STATE["opt"])
torch.optim.Adam = AdamFromState

def trim(a, p=1.0):
    q = np.quantile(a, 1 - p / 100, method="higher"); return float(a[a <= q].mean())

cfg_dir = create_jena_climate_config_json(out_dir=tempfile.mkdtemp())
tr = T.Trainer(config_path=cfg_dir, auto_gen=False, save_dir=None, data_set="jena_climate")
for k in list(tr.run_cfgs):
    if k != a.model: del tr.run_cfgs[k]
cfg = tr.run_cfgs[a.model]
cfg.seeds = [a.seed]; cfg.epochs = 1; cfg.beta_warmup_update_state = 0; cfg.K_eval = a.K_eval
cfg.use_amp = False; cfg.use_compile = False

out = Path(a.out) / f"seed_{a.seed}_{a.model}"; out.mkdir(parents=True, exist_ok=True)
hist = []; best = None; bad = 0
for ep in range(0, a.epochs + 1):
    t0 = time.time()
    if ep == 0:  # the checkpoint as saved, scored by the same evaluation
        m = _build(vars(cfg)); m.load_state_dict(STATE["model"], strict=True)
        if cfg.double: m = m.double()
        res = tr.eval_regression_stateful(m, None, eval_cfg=cfg); train_logs = sd.get("metrics", {})
    else:
        r = tr.train_stateful(a.model).runs[a.seed]
        STATE["model"] = {k.replace("_orig_mod.", ""): v.detach().clone() for k, v in r.model.state_dict().items()}
        STATE["opt"] = r.optimizer.state_dict(); res = r.test_metrics; train_logs = r.logs
    nll = np.asarray(res["series__nll_pt"]).reshape(len(res["series__nll_pt"]), -1).mean(1)
    mse = np.asarray(res["series__mse_pt"]).reshape(len(res["series__mse_pt"]), -1).mean(1)
    rec = dict(epoch_extra=ep, train_loss=float(train_logs.get("loss", float("nan"))), train_nll=float(train_logs.get("nll", float("nan"))),
               train_kl=float(train_logs.get("kl", float("nan"))), test_nll_trim=trim(nll), test_nll_mean=float(nll.mean()),
               test_nll_med=float(np.median(nll)), test_mse_trim=trim(mse), test_mse_mean=float(mse.mean()), test_mse_med=float(np.median(mse)),
               sec=time.time() - t0)
    hist.append(rec); print("UNDERFIT", json.dumps(rec), flush=True)
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    if best is None or rec["test_nll_trim"] < best - 1e-3:
        best = rec["test_nll_trim"]; bad = 0
        torch.save({"model_state": STATE["model"], "optimizer_state": STATE["opt"], "extra_epochs": ep}, out / "best_model.pt")
    else:
        bad += 1
        if bad >= a.patience: print("stopping: no improvement in trimmed test NLL for", a.patience, "epochs"); break
