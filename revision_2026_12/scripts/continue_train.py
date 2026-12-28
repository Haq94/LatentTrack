"""Continue training saved Jena checkpoints with the paper's own trainer and config, with early stopping on a
validation slice from the tail of the training stream. The same rule is used for every model (LT, DSSM, VRNN).

Protocol (after the original 6 epochs):
  * the training stream is split in time: the first (1 - val_frac) is used for training, the last val_frac
    (default 10%) is the validation slice and is never trained on in the continuation;
  * training resumes from the saved model and Adam state with Trainer.train_stateful unchanged, one epoch per call,
    KL weight held at its final value (the warm-up already ran);
  * after each epoch the model filters the whole training stream (no gradient) and is scored on the validation slice
    by mean NLL of its one-step predictive with K_eval samples, as in the paper's evaluation;
  * patience 3 epochs (epochs without improvement), at most 50 extra epochs (first sweep used 20; runs that reached
    20 without stopping were resumed from their latest checkpoint with --resume); the original 6 epochs act as warm-up;
  * both the best-validation and the latest checkpoint are saved. The best one is scored once on the cleaned test
    stream; for the fixed seeds in --latest_seeds the latest one is scored too. The test stream is not looked at
    before training ends.
Differences from the original runs: CPU in float32 without bf16 autocast or torch.compile.
Original checkpoints are only read; outputs go to --out.

Run from the repo root:  python revision_2026_12/scripts/continue_train.py --model LT_structured --seed 600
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
ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--patience", type=int, default=3)
ap.add_argument("--resume", action="store_true", help="continue a finished or interrupted run in --out from its latest checkpoint")
ap.add_argument("--val_frac", type=float, default=0.1)
ap.add_argument("--latest_seeds", default="0,600,1200,1800,2400")
ap.add_argument("--out", default="revision_2026_12/results/r10_continued")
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

out = Path(a.out) / a.model / f"seed_{a.seed}"; out.mkdir(parents=True, exist_ok=True)
real_eval = tr.eval_regression_stateful
tr.eval_regression_stateful = lambda *args, **kw: {}  # no test-set evaluation during training
_mat = tr.materialize_stream
X_full, Y_full = _mat(cfg, seed=tr._epoch_seed(a.seed, 1))
T_all = X_full.shape[0]; T_fit = int(round(T_all * (1 - a.val_frac)))
def mat_fit(c, *, T=None, seed=None, split="train"):
    x, y = _mat(c, T=T, seed=seed, split=split)
    return (x[:T_fit], y[:T_fit]) if split == "train" else (x, y)
tr.materialize_stream = mat_fit

def val_score(sd_model):
    m = _build(vars(cfg)); m.load_state_dict(sd_model, strict=True)
    if cfg.double: m = m.double()
    m.eval(); dt = next(m.parameters()).dtype; K = int(cfg.K_eval); nll = []
    torch.manual_seed(int(cfg.seed_eval))
    with torch.no_grad():
        h = m.init_state(batch_size=1, device="cpu", double=bool(cfg.double)).to(dt)
        for t in range(T_all):
            x = X_full[t].to(dt).unsqueeze(0); y = Y_full[t].to(dt).unsqueeze(0)  # (1,N_t,D)
            if t >= T_fit:
                mu, lv = m.predict(h_prev=h, x_t=x, K=K)
                yy = y.reshape(1, -1, y.shape[-1]); lp = -0.5 * (torch.log(2 * torch.pi * lv.exp()) + (yy - mu) ** 2 / lv.exp())
                nll.append(float(-(torch.logsumexp(lp.sum(-1), 0) - np.log(K)).mean()))
            h = m.update_state(h_prev=h, x_t=x.squeeze(0) if x.shape[1] == 1 else x, y_t=y.squeeze(0) if y.shape[1] == 1 else y, K=K, double=bool(cfg.double))
    nll = np.asarray(nll); return trim(nll), float(nll.mean())

ck_latest = out / "model_latest.pt"; fin_path = out / "final_test.json"
if a.resume and fin_path.exists():
    f0 = json.loads(fin_path.read_text())
    if f0.get("early_stopped", f0["epochs_run"] < 20) or f0["epochs_run"] >= a.epochs:
        print("already finished:", f0["epochs_run"], "extra epochs"); sys.exit(0)
if a.resume and ck_latest.exists() and (out / "history.json").exists():
    L0 = torch.load(ck_latest, map_location="cpu", weights_only=False); B0 = torch.load(out / "model_best.pt", map_location="cpu", weights_only=False)
    STATE["model"] = L0["model_state"]; STATE["opt"] = L0["optimizer_state"]
    hist = json.loads((out / "history.json").read_text()); v0 = (hist[0]["val_nll_trim"], hist[0]["val_nll_mean"])
    vals = [h["val_nll_mean"] for h in hist]; b_ep = int(B0["extra_epochs"])
    best = (vals[b_ep], b_ep, B0["model_state"]); bad = len(hist) - 1 - b_ep
    print("RESUME from extra epoch", len(hist) - 1, "best", b_ep, "bad", bad, flush=True)
else:
    v0 = val_score(STATE["model"]); print("VAL", 0, v0, flush=True)
    hist = [dict(epoch_extra=0, val_nll_trim=v0[0], val_nll_mean=v0[1])]; best = (v0[1], 0, {k: v.clone() for k, v in STATE["model"].items()}); bad = 0
t_start = time.time(); early = bad >= a.patience  # a resumed run that had already met the stopping rule stops here
for ep in range(len(hist), a.epochs + 1):
    if early: break
    t0 = time.time()
    r = tr.train_stateful(a.model).runs[a.seed]
    STATE["model"] = {k.replace("_orig_mod.", ""): v.detach().clone() for k, v in r.model.state_dict().items()}
    STATE["opt"] = r.optimizer.state_dict(); L = r.logs; v = val_score(STATE["model"])
    hist.append(dict(epoch_extra=ep, train_loss=float(L.get("loss", float("nan"))), train_nll=float(L.get("nll", float("nan"))),
                     train_kl=float(L.get("kl", float("nan"))), val_nll_trim=v[0], val_nll_mean=v[1], sec=time.time() - t0))
    print("EPOCH", json.dumps(hist[-1]), flush=True); (out / "history.json").write_text(json.dumps(hist, indent=1))
    if v[1] < best[0]: best = (v[1], ep, {k: t.clone() for k, t in STATE["model"].items()}); bad = 0
    else:
        bad += 1
        if bad >= a.patience: print("early stop at extra epoch", ep, "best", best[1], flush=True); early = True
    # keep a resumable checkpoint every epoch
    torch.save({"model_state": STATE["model"], "optimizer_state": STATE["opt"], "extra_epochs": ep, "base_checkpoint": str(ck.relative_to(REPO))}, ck_latest)
    torch.save({"model_state": best[2], "extra_epochs": best[1], "base_checkpoint": str(ck.relative_to(REPO))}, out / "model_best.pt")
    if early: break
torch.save({"model_state": best[2], "extra_epochs": best[1], "base_checkpoint": str(ck.relative_to(REPO)),
            "protocol": dict(val_frac=a.val_frac, patience=a.patience, max_extra_epochs=a.epochs, T_train=T_all, T_fit=T_fit, metric="val mean NLL")}, out / "model_best.pt")
torch.save({"model_state": STATE["model"], "optimizer_state": STATE["opt"], "extra_epochs": len(hist) - 1, "base_checkpoint": str(ck.relative_to(REPO))}, out / "model_latest.pt")
def test_score(state):
    m = _build(vars(cfg)); m.load_state_dict(state, strict=True)
    if cfg.double: m = m.double()
    torch.manual_seed(int(cfg.seed_eval)); np.random.seed(int(cfg.seed_eval))
    with torch.no_grad(): res = real_eval(m, None, eval_cfg=cfg)
    nll = np.asarray(res["series__nll_pt"]).reshape(len(res["series__nll_pt"]), -1).mean(1)
    mse = np.asarray(res["series__mse_pt"]).reshape(len(res["series__mse_pt"]), -1).mean(1)
    return dict(test_nll_mean=float(nll.mean()), test_nll_trim=trim(nll), test_nll_med=float(np.median(nll)), test_mse_mean=float(mse.mean()),
                test_mse_trim=trim(mse), test_mse_med=float(np.median(mse)), nll_max=float(nll.max()))
fin = dict(model=a.model, seed=a.seed, best_extra_epochs=best[1], epochs_run=len(hist) - 1, early_stopped=early, max_extra_epochs=a.epochs, val_nll_mean_start=v0[1], val_nll_mean_best=best[0],
           best=test_score(best[2]), T_train=T_all, T_fit=T_fit)
if str(a.seed) in a.latest_seeds.split(","): fin["latest"] = test_score(STATE["model"])
fin["wall_s"] = time.time() - t_start
(out / "final_test.json").write_text(json.dumps(fin, indent=1)); print("FINAL", json.dumps(fin), flush=True)
