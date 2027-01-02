"""Distribution-shift test on ETTm1 (Zhou et al. 2021, official ETDataset repo), with the paper's own trainer,
models and eval (imported unchanged through run_faithful.py) and the same stopping rule as the continued Jena runs.

Data (ettm1c): 15-minute rows, x_t = the 6 load readings + the current oil temperature OT_t, y = OT_{t+1}
(the same construction as Jena, whose inputs include the current temperature). Split: his 70/30 time split.
The test period's OT mean is 1.28 training SDs below the training mean (documented shift, e.g. RevIN, FSNet).

Protocol, identical for LT-Structured, LT-Unstructured, DSSM and VRNN:
  * configs: his Jena common.json and model jsons, only dataset fields changed (run_faithful.write_configs);
  * all training uses the first 90% of the training stream; the last 10% is the validation slice (never trained on,
    stricter than Jena, where the original 6 epochs saw the whole training stream);
  * phase A: his Trainer.train_stateful for 6 epochs (Jena's epoch count) with his KL warm-up rule (3 epochs of updates);
  * phase B: one epoch per call from the phase-A model and Adam state, KL weight at its final value; after each epoch
    the model filters the whole training stream and is scored by mean NLL on the validation slice (K_eval samples);
    patience 3 epochs, at most --cap extra epochs (100);
  * the best-validation checkpoint (over phase A's end and every phase-B epoch) is scored once on the test stream,
    with the plain metrics and the mixture calibration metrics of calib.py. The test stream is not looked at before.
CPU, float32, no autocast / compile (his trainer only uses those on CUDA).

usage (repo root): python revision_2026_12/scripts/shift_train.py --model LT_structured --seed 0 [--resume]
"""
import sys as _sys, os as _os
if "--stride_state" in _sys.argv:  # change to his setup (Haq approved Dec 28): overlapping windows; patch before his trainer loads
    _sys.path.insert(0, _os.path.dirname(_os.path.abspath(__file__))); import trainer_overlap  # noqa: F401
if "MC-DO" in _sys.argv:  # static baseline: same protocol, separate script
    import runpy as _runpy  # run in this process so the queue's core count still sees it
    _runpy.run_path(_os.path.join(_os.path.dirname(_os.path.abspath(__file__)), "static_train.py"), run_name="__main__"); _sys.exit(0)

import argparse, json, os, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent; REPO = HERE.parents[1]
sys.path.insert(0, str(HERE))
import run_faithful as RF  # noqa: E402  (puts his repo copy on sys.path)
import training.trainer as T  # noqa: E402  (his trainer, same module object run_faithful imported)
from calib import calib_metrics  # noqa: E402

_FD = Path(os.environ.get("LT_FILTER_DATA", "/home/user/campaign/data/filter"))  # override for other machines (Dec 30)
RF.DATASETS["lorenz96"] = dict(csv=(_FD / "lorenz96.csv"), target_col="y", drop_cols=["date"], x_dim=20, horizon=1, downsample=1)
RF.DATASETS["airq"] = dict(csv=(_FD / "airq_aoti.csv"), target_col="y", drop_cols=["date", "y_observed"], x_dim=12, horizon=1, downsample=1)
# Change-target versions (Haq approved Dec 28): target = next reading minus the current one; air quality divided by the PM2.5 level's training SD
RF.DATASETS["lorenz96d"] = dict(csv=(_FD / "lorenz96_change.csv"), target_col="dy", drop_cols=["date", "y"], x_dim=20, horizon=1, downsample=1)
RF.DATASETS["airqd"] = dict(csv=(_FD / "airq_aoti_change.csv"), target_col="dy_scaled", drop_cols=["date", "y_observed", "y"], x_dim=12, horizon=1, downsample=1)
RF.DATASETS["windd"] = dict(csv=(_FD / "wind_hourly_change.csv"), target_col="dy_scaled", drop_cols=["date", "y_observed", "y"], x_dim=14, horizon=1, downsample=1)  # wind farm T290 + 6 neighbours, hourly, change target (Dec 28)
RF.DATASETS["trafficd"] = dict(csv=(_FD / "traffic_hourly_change.csv"), target_col="dy_scaled", drop_cols=["date", "y_observed", "y"], x_dim=14, horizon=1, downsample=1)  # road sensor T572 + 6 neighbours, hourly, change target
RF.DATASETS["londond"] = dict(csv=(_FD / "london_change.csv"), target_col="dy_scaled", drop_cols=["date", "y_observed", "y"], x_dim=6, horizon=1, downsample=1)  # London GR9 PM2.5/PM10/NO2, hourly, change target
# Electricity day-ahead prices (Dec 29, Haq: dataset with extreme drift): target market + 6 neighbouring markets, hourly 2019-2022, change target
_ED = Path(os.environ.get("LT_ELEC_DATA", "/mnt/project-files/lt-electricity/data"))
RF.DATASETS["elecde"] = dict(csv=_ED / "elec_de_change.csv", target_col="dy_scaled", drop_cols=["date", "y_observed", "y"], x_dim=14, horizon=1, downsample=1)  # Germany-Luxembourg
RF.DATASETS["elecno2"] = dict(csv=_ED / "elec_no2_change.csv", target_col="dy_scaled", drop_cols=["date", "y_observed", "y"], x_dim=14, horizon=1, downsample=1)  # southern Norway
RF.DATASETS["pedmel"] = dict(csv=Path(os.environ.get("LT_PED_DATA", "/mnt/project-files/lt-pedestrian/data")) / "ped_mel_change.csv", target_col="dy_scaled", drop_cols=["date", "y_observed", "y"], x_dim=14, horizon=1, downsample=1)  # Melbourne pedestrians T9 + 6 sensors (Dec 30, from the pedestrian machine)
# LT variants (revision Dec 27), all near VRNN's 20,758 parameters on Jena; v3 is LTCarry (lt_carry.py)
VARIANTS = {"LT_structured": ("LT_structured", {}), "v1": ("LT_structured", dict(state_dim=56, pred_hidden=16, hyper_hidden_dim=12)),
            "v2": ("LT_structured", dict(state_dim=48, pred_hidden=20, hyper_hidden_dim=12)), "v3": ("LT_structured", {}),
            "LT_unstructured": ("LT_unstructured", {}), "VRNN": ("VRNN", {}), "DSSM": ("DSSM", {}), "GRU": ("DSSM", {}),
            "LT_structured_ig": ("LT_structured", {}), "LT_unstructured_ig": ("LT_unstructured", {}),
            "LT_structured_hpred": ("LT_structured", {}),
            "LT_structured_film": ("LT_structured", {}),
            "LT_structured_films": ("LT_structured", {}),
            **{f"LT_structured_ad_{k}": ("LT_structured", {}) for k in ["film", "film_shared", "shift", "scale", "lora1", "lora2", "last", "subspace", "lora1w", "lora2w", "lorab4"]},
            **{f"LT_structured_abl_{k}": ("LT_structured", {}) for k in ["hh8", "hh32", "z4", "z16", "H5", "H16", "trmlp"]}}  # adapter taxonomy (lt_adapter_kinds.py)  # _films = adapter with a small shared predictor (lt_adapter.SMALL)  # _film = LT as an adapter on a shared predictor (lt_adapter.py, Dec 30)  # _hpred = diagnostic ablation, predictor also sees P h_{t-1} (lt_hpred.py)  # _ig = innovation-gated LT (lt_innov.py, Dec 30)

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True, choices=list(VARIANTS))
ap.add_argument("--seed", type=int, required=True); ap.add_argument("--ds", required=True, choices=["lorenz96", "airq", "lorenz96d", "airqd", "windd", "trafficd", "londond", "elecde", "elecno2", "jenac", "pedmel"])
ap.add_argument("--warm_epochs", type=int, default=6); ap.add_argument("--cap", type=int, default=100)
ap.add_argument("--patience", type=int, default=3); ap.add_argument("--val_frac", type=float, default=0.1)
ap.add_argument("--ystd", action="store_true", help="standardise the target with training-split mean and SD"); ap.add_argument("--K_eval", type=int, default=100); ap.add_argument("--resume", action="store_true")
ap.add_argument("--stride_state", type=int, default=0, help="change to his setup: overlapping windows, update every N steps (0 = his chunk style)"); ap.add_argument("--out", default=str(REPO / "revision_2026_12/results/r13_filter"))
a = ap.parse_args()
torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "1")))
KEY, OVR = VARIANTS[a.model]
out = Path(a.out) / a.ds / a.model / f"seed_{a.seed}"; out.mkdir(parents=True, exist_ok=True)
fin_path, ck_latest, ck_best = out / "final_test.json", out / "model_latest.pt", out / "model_best.pt"
if a.resume and fin_path.exists():
    print("already finished"); sys.exit(0)

cfg_dir = RF.write_configs(a.ds, a.seed, out / "configs")
c = json.loads((cfg_dir / "common.json").read_text())
n_fit = int(round(RF.n_train_sets(a.ds) * (1 - a.val_frac)))
c["train"]["beta_warmup_update_state"] = int(3 * -(-n_fit // int(c["train"]["window_state"])))  # his 3-epoch rule, on the fit part
c["train"]["epochs"] = a.warm_epochs
if a.stride_state: c["train"]["train_style"] = "overlap"; c["train"]["stride_state"] = int(a.stride_state)
if a.stride_state: c["train"]["beta_warmup_update_state"] = int(3 * -(-n_fit // int(a.stride_state)))  # his 3-epoch KL warm-up rule, counted in overlap updates
c["_shift_note"] = "beta_warmup_update_state recomputed with his 3-epoch rule on the 90% fit part; epochs = warm-up epochs"
(cfg_dir / "common.json").write_text(json.dumps(c, indent=2))

STATE = {}
_build = T.build_model_from_cfg
from lt_carry import LTCarry
from utils.model_builders import _build_lt
def _build_v(cfg):
    cfg = dict(cfg); cfg.update(OVR)
    if a.model == "GRU":  # plain GRU baseline (gru_baseline.py), trained under DSSM's config entry
        from utils.model_builders import _get_x_dim, _get_y_dim
        from gru_baseline import GRUGauss
        return GRUGauss(x_dim=_get_x_dim(cfg), y_dim=_get_y_dim(cfg))
    if "_abl_" in a.model:
        from utils.model_builders import _get_x_dim, _get_y_dim
        from lt_adapter_kinds import make_ablation
        return make_ablation(_build, cfg, _get_x_dim(cfg), _get_y_dim(cfg), a.model.split("_abl_")[1])
    if "_ad_" in a.model:
        from utils.model_builders import _get_x_dim, _get_y_dim
        from lt_adapter_kinds import make_kind
        return make_kind(_build, cfg, _get_x_dim(cfg), _get_y_dim(cfg), a.model.split("_ad_")[1])
    if a.model.endswith("_film") or a.model.endswith("_films"):
        from utils.model_builders import _get_x_dim, _get_y_dim
        from lt_adapter import make_adapter, SMALL
        return make_adapter(_build, cfg, _get_x_dim(cfg), _get_y_dim(cfg), **(SMALL if a.model.endswith("_films") else {}))
    if a.model.endswith("_hpred"):
        from utils.model_builders import _get_x_dim, _get_y_dim
        from lt_hpred import make_hpred
        return make_hpred(_build, cfg, _get_x_dim(cfg), _get_y_dim(cfg))
    if a.model.endswith("_ig"):
        from lt_innov import make_gated
        return make_gated(_build(cfg))
    if a.model != "v3": return _build(cfg)
    from utils.model_builders import _get_x_dim, _get_y_dim
    from models.predictor_template import predictor_template
    xd, yd = _get_x_dim(cfg), _get_y_dim(cfg)
    return LTCarry(h_dim=int(cfg["state_dim"]), x_dim=xd, y_dim=yd, z_dim=int(cfg["z_dim"]), hyper_hidden_dim=int(cfg["hyper_hidden_dim"]),
                   enc_dim=int(cfg["enc_dim"]), predictor=predictor_template(x_dim=xd, y_dim=yd, hidden_dim=int(cfg["pred_hidden"])),
                   kl_mc=int(cfg.get("kl_mc", 1)))
def build_from_state(cfg):
    m = _build_v(cfg)
    if STATE: m.load_state_dict(STATE["model"], strict=True)
    return m
T.build_model_from_cfg = build_from_state
_Adam = torch.optim.Adam
class AdamFromState(_Adam):
    def __init__(self, params, **kw):
        super().__init__(params, **kw)
        if STATE: self.load_state_dict(STATE["opt"])
torch.optim.Adam = AdamFromState

RF.FaithfulTrainer.y_standardize = bool(a.ystd)
tr = RF.FaithfulTrainer(config_path=cfg_dir, model_list=[KEY], auto_gen=False, save_dir=None, data_set=a.ds)
cfg = tr.run_cfgs[KEY]; cfg.seeds = [a.seed]; cfg.K_eval = a.K_eval; cfg.use_amp = False; cfg.use_compile = False
real_eval = tr.eval_regression_stateful
tr.eval_regression_stateful = lambda *args, **kw: {}  # no test evaluation during training
_mat = tr.materialize_stream
X_full, Y_full = _mat(cfg, seed=tr._epoch_seed(a.seed, 1))
T_all = X_full.shape[0]; T_fit = int(round(T_all * (1 - a.val_frac)))
def mat_fit(cc, *, T=None, seed=None, split="train"):
    x, y = _mat(cc, T=T, seed=seed, split=split)
    return (x[:T_fit], y[:T_fit]) if split == "train" else (x, y)
tr.materialize_stream = mat_fit

def trim(v, p=1.0):
    q = np.quantile(v, 1 - p / 100, method="higher"); return float(v[v <= q].mean())

def val_score(sd_model):
    m = _build_v(vars(cfg)); m.load_state_dict(sd_model, strict=True)
    if cfg.double: m = m.double()
    m.eval(); dt = next(m.parameters()).dtype; K = int(cfg.K_eval); nll = []
    torch.manual_seed(int(cfg.seed_eval))
    with torch.no_grad():
        h = m.init_state(batch_size=1, device="cpu", double=bool(cfg.double)).to(dt)
        for t in range(T_all):
            x = X_full[t].to(dt).unsqueeze(0); y = Y_full[t].to(dt).unsqueeze(0)
            if t >= T_fit:
                mu, lv = m.predict(h_prev=h, x_t=x, K=K)
                yy = y.reshape(1, -1, y.shape[-1]); lp = -0.5 * (torch.log(2 * torch.pi * lv.exp()) + (yy - mu) ** 2 / lv.exp())
                nll.append(float(-(torch.logsumexp(lp.sum(-1), 0) - np.log(K)).mean()))
            h = m.update_state(h_prev=h, x_t=x.squeeze(0) if x.shape[1] == 1 else x, y_t=y.squeeze(0) if y.shape[1] == 1 else y, K=K, double=bool(cfg.double))
    nll = np.asarray(nll); return trim(nll), float(nll.mean())

def run_epochs(n):
    cfg.epochs = n; r = tr.train_stateful(KEY).runs[a.seed]
    STATE["model"] = {k.replace("_orig_mod.", ""): v.detach().clone() for k, v in r.model.state_dict().items()}
    STATE["opt"] = r.optimizer.state_dict(); return r.logs

t_start = time.time()
if a.resume and ck_latest.exists() and (out / "history.json").exists():
    L0 = torch.load(ck_latest, map_location="cpu", weights_only=False); B0 = torch.load(ck_best, map_location="cpu", weights_only=False)
    STATE["model"], STATE["opt"] = L0["model_state"], L0["optimizer_state"]
    hist = json.loads((out / "history.json").read_text()); vals = [h["val_nll_mean"] for h in hist]
    b_ep = int(B0["extra_epochs"]); best = (vals[b_ep], b_ep, B0["model_state"]); bad = len(hist) - 1 - b_ep
    cfg.beta_warmup_update_state = 0
    print("RESUME from extra epoch", len(hist) - 1, "best", b_ep, "bad", bad, flush=True)
else:
    t0 = time.time(); L = run_epochs(a.warm_epochs); v = val_score(STATE["model"])
    hist = [dict(epoch_extra=0, warm_epochs=a.warm_epochs, train_nll=float(L.get("nll", float("nan"))), val_nll_trim=v[0], val_nll_mean=v[1], sec=time.time() - t0)]
    best = (v[1], 0, {k: t.clone() for k, t in STATE["model"].items()}); bad = 0
    print("WARM", json.dumps(hist[-1]), flush=True)
    (out / "history.json").write_text(json.dumps(hist, indent=1))
    torch.save({"model_state": STATE["model"], "optimizer_state": STATE["opt"], "extra_epochs": 0}, ck_latest)
    torch.save({"model_state": best[2], "extra_epochs": 0}, ck_best)
    cfg.beta_warmup_update_state = 0  # KL weight at its final value from here on
early = False
for ep in range(len(hist), a.cap + 1):
    if bad >= a.patience: early = True; break
    t0 = time.time(); L = run_epochs(1); v = val_score(STATE["model"])
    hist.append(dict(epoch_extra=ep, train_loss=float(L.get("loss", float("nan"))), train_nll=float(L.get("nll", float("nan"))),
                     train_kl=float(L.get("kl", float("nan"))), val_nll_trim=v[0], val_nll_mean=v[1], sec=time.time() - t0))
    print("EPOCH", json.dumps(hist[-1]), flush=True); (out / "history.json").write_text(json.dumps(hist, indent=1))
    if v[1] < best[0]: best = (v[1], ep, {k: t.clone() for k, t in STATE["model"].items()}); bad = 0
    else: bad += 1
    torch.save({"model_state": STATE["model"], "optimizer_state": STATE["opt"], "extra_epochs": ep}, ck_latest)
    torch.save({"model_state": best[2], "extra_epochs": best[1]}, ck_best)
    if bad >= a.patience: print("early stop at extra epoch", ep, "best", best[1], flush=True); early = True; break

m = _build_v(vars(cfg)); m.load_state_dict(best[2], strict=True)
if cfg.double: m = m.double()
torch.manual_seed(int(cfg.seed_eval)); np.random.seed(int(cfg.seed_eval))
with torch.no_grad(): res = real_eval(m, None, eval_cfg=cfg)
nll = np.asarray(res["series__nll_pt"]).reshape(len(res["series__nll_pt"]), -1).mean(1)
mse = np.asarray(res["series__mse_pt"]).reshape(len(res["series__mse_pt"]), -1).mean(1)
yv = np.asarray(res["series__y"]).reshape(len(nll), -1).mean(1)
np.savez_compressed(out / "test_series.npz", nll=nll, mse=mse, y=yv, mean=np.asarray(res["series__mean"]).reshape(len(nll), -1).mean(1),
                    var_tot=np.asarray(res["series__var_tot"]).reshape(len(nll), -1).mean(1))
fin = dict(model=a.model, overrides=OVR, ystd=bool(a.ystd), y_stats=(RF.target_stats(a.ds) if a.ystd else None), n_params=int(sum(p.numel() for p in m.parameters())), seed=a.seed, ds=a.ds, warm_epochs=a.warm_epochs, best_extra_epochs=best[1], epochs_run=len(hist) - 1,
           early_stopped=early, cap=a.cap, patience=a.patience, val_nll_mean_best=best[0], T_train=T_all, T_fit=T_fit, wall_s=time.time() - t_start,
           test=dict(nll_mean=float(nll.mean()), nll_trim=trim(nll), nll_med=float(np.median(nll)), nll_max=float(nll.max()),
                     mse_mean=float(mse.mean()), mse_trim=trim(mse), mse_med=float(np.median(mse)), **calib_metrics(res)))
fin_path.write_text(json.dumps(fin, indent=1)); print("FINAL", json.dumps(fin), flush=True)
