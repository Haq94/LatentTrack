"""Faithful LatentTrack runs on a new real time-series dataset, using Haq's own code.

Everything model/training/eval related is imported unchanged from Haq's repo copy
(orig/lt_full = Drive tree "ICML" repo: training/trainer.py, models/*, utils/*, data/*).

The ONLY additions here are:
  1. CsvStream: a subclass of his data.jena_climate.JenaClimate that points the same
     streaming / time-split / train-only standardisation logic at another CSV instead of
     downloading the Jena zip (download + extract helpers are bypassed, nothing else).
  2. FaithfulTrainer: a subclass of his Trainer whose _make_dataset() returns a CsvStream
     for the new dataset names and defers to his implementation otherwise.
  3. A config writer that copies his Jena common.json + model jsons and changes only the
     dataset-specific fields (listed in DATASETS below and in the written common.json).

Usage:
  python run_faithful.py --ds etth1 --model LT_structured --seed 0
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import os as _os_rf
SRC = Path(_os_rf.environ.get("LT_ORIG", "/home/user/campaign/orig/lt_full"))  # his original code; LT_ORIG points elsewhere on another machine
sys.path.insert(0, str(SRC))

import data.jena_climate as jc  # noqa: E402  (his module)
from training.trainer import Trainer  # noqa: E402  (his trainer, unchanged)

HERE = Path(__file__).resolve().parent
DATA = Path(_os_rf.environ.get("LT_DATA", "/home/user/campaign/data"))

# Dataset-specific fields. Everything else is copied from his Jena common.json.
# Jena: 10-min rows, downsample 6 -> hourly sets, horizon 6 raw rows -> 1 hour ahead.
# ETT : hourly rows, downsample 1 -> hourly sets, horizon 1 row     -> 1 hour ahead.
DATASETS = {
    "etth1": dict(csv=DATA / "ett/ETTh1.csv", target_col="OT", drop_cols=["date"], x_dim=6,
                  horizon=1, downsample=1),
    "etth2": dict(csv=DATA / "ett/ETTh2.csv", target_col="OT", drop_cols=["date"], x_dim=6,
                  horizon=1, downsample=1),
    # Online-forecasting setting (as in FSNet/OneNet on ETT): x_t = 6 load covariates at t plus the
    # last 8 revealed OT values (OT_t ... OT_{t-7}); y = OT_{t+1}.  Same x for every model.
    "etth1l": dict(csv=DATA / "ett/ETTh1_lag8.csv", target_col="OT", drop_cols=["date"], x_dim=14,
                   horizon=1, downsample=1),
    # Closest structural match to Jena (where x includes Tpot, a near-copy of the current target):
    # x_t = 6 load covariates + OT_t (current, already revealed), y = OT_{t+1}; no other lags.
    "etth2c": dict(csv=DATA / "ett/ETTh2_cur.csv", target_col="OT", drop_cols=["date"], x_dim=7,
                   horizon=1, downsample=1),
    # Electricity (LSTNet release, 321 clients, hourly 2012-2014): target client 140 (median load),
    # x = its current load + current loads of the 6 clients most correlated with it on the train split;
    # y = client 140 load at t+1. Units: 100 kW (so values are of order 1-10, like Jena degC).
    "elec140": dict(csv=DATA / "elec/elec_c140.csv", target_col="y", drop_cols=["date"], x_dim=7,
                    horizon=1, downsample=1),
    # Second Electricity client for robustness: client 112 (75th-percentile mean load), same construction, 100 kW units.
    "elec140d": dict(csv=DATA / "elec/elec_c140_diff.csv", target_col="y", drop_cols=["date"], x_dim=7, horizon=1, downsample=1),  # target = one-hour change in load
    "elec112": dict(csv=DATA / "elec/elec_c112.csv", target_col="y", drop_cols=["date"], x_dim=7,
                    horizon=1, downsample=1),
    # Jena Climate with the -9999 sensor error code (wv, max. wv; all in the eval split) set to 0, as in the paper's Data section.
    "jenac": dict(csv=DATA / "jena/jena_climate_clean.csv", target_col="T (degC)", drop_cols=["Date Time"], x_dim=13,
                  horizon=6, downsample=6),
    "etth2l": dict(csv=DATA / "ett/ETTh2_lag8.csv", target_col="OT", drop_cols=["date"], x_dim=14,
                   horizon=1, downsample=1),
}


class CsvStream(jc.JenaClimate):
    """His JenaClimate stream, pointed at a local CSV (download/extract bypassed only)."""

    def __init__(self, *, csv_path: str, **kw):
        old_d, old_e = jc._download_if_needed, jc._extract_if_needed
        jc._download_if_needed = lambda root, url=None: None
        jc._extract_if_needed = lambda root: Path(csv_path)
        try:
            super().__init__(**kw)
        finally:
            jc._download_if_needed, jc._extract_if_needed = old_d, old_e


class StdTargetStream(CsvStream):
    """Optional: also standardise the target with TRAIN-split stats (x is already standardised by his code)."""

    def __init__(self, *, y_mean: float, y_std: float, **kw):
        super().__init__(**kw)
        self.y_mean, self.y_std = float(y_mean), float(y_std)

    def __iter__(self):
        for X, Y, t in super().__iter__():
            yield X, (Y - self.y_mean) / self.y_std, t


def target_stats(ds: str, split_frac: float = 0.7):
    import numpy as np, csv as _csv
    d = DATASETS[ds]
    with open(d["csv"]) as f:
        r = _csv.reader(f)
        h = next(r)
        j = h.index(d["target_col"])
        ys = np.array([float(row[j]) for row in r])
    n_tr = int(len(ys) * split_frac)
    tr = ys[:n_tr:d["downsample"]]
    return float(tr.mean()), float(tr.std())


class FaithfulTrainer(Trainer):
    y_standardize = False

    def _make_dataset(self, cfg, *, split: str, T=None, seed=None):
        ds_name = self._dataset_name(cfg)
        if ds_name not in DATASETS:
            return super()._make_dataset(cfg, split=split, T=T, seed=seed)
        d = DATASETS[ds_name]
        g = self._cfg_get
        kw = dict(
            csv_path=str(d["csv"]),
            root=str(HERE / "work" / ds_name),
            mode="train" if str(split).lower() == "train" else "eval",
            train_frac=float(g(cfg, "split_frac", 0.7)),
            target_col=d["target_col"],
            drop_cols=tuple(d["drop_cols"]),
            horizon=int(g(cfg, "horizon", 1)),
            N_t=int(g(cfg, "N_t", 1)),
            downsample=int(g(cfg, "downsample", 1)),
            standardize=True,
            double=cfg.double,
        )
        if self.y_standardize:
            m, sd = target_stats(ds_name, float(g(cfg, "split_frac", 0.7)))
            return StdTargetStream(y_mean=m, y_std=sd, **kw)
        return CsvStream(**kw)


def n_train_sets(ds: str, split_frac: float = 0.7) -> int:
    d = DATASETS[ds]
    n_rows = sum(1 for _ in open(d["csv"])) - 1
    return int(n_rows * split_frac) // d["downsample"]


def write_configs(ds: str, seed: int, out: Path) -> Path:
    """His Jena configs with only dataset fields changed. Returns the config dir."""
    out.mkdir(parents=True, exist_ok=True)
    common = json.loads((SRC / "configs/a/common.json").read_text())  # Jena common.json (his)
    d = DATASETS[ds]
    c = copy.deepcopy(common)
    c["experiment"] = ds
    c["data"]["name"] = ds
    c["data"]["x_dim"] = d["x_dim"]
    for sec in ("train", "eval"):
        c[sec]["horizon"] = d["horizon"]
        c[sec]["downsample"] = d["downsample"]
    c["train"]["seeds"] = [int(seed)]
    # His comment: beta_warmup_update_state 575 = "roughly 3 epochs for chunk with window 256"
    # on Jena (~49k train sets). Keep the same rule (3 epochs of window-256 updates) here.
    W = int(c["train"]["window_state"])
    upd_per_epoch = -(-n_train_sets(ds) // W)
    c["train"]["beta_warmup_update_state"] = int(3 * upd_per_epoch)
    c["_faithful_note"] = (
        "Copied from Haq's jena_climate common.json; changed only: experiment, data.name, data.x_dim, "
        "horizon, downsample, seeds (one per process), beta_warmup_update_state (same 3-epoch rule). "
        "use_amp/use_compile are CUDA-only in his trainer and are inactive on CPU."
    )
    (out / "common.json").write_text(json.dumps(c, indent=2))
    for m in ("LT_structured", "LT_unstructured", "DSSM", "VRNN"):
        (out / f"{m}.json").write_text((SRC / "configs" / f"{m}.json").read_text())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds", required=True, choices=sorted(DATASETS))
    ap.add_argument("--model", required=True, choices=["LT_structured", "LT_unstructured", "DSSM", "VRNN"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--ystd", action="store_true", help="standardise target with train-split stats")
    ap.add_argument("--epochs", type=int, default=None, help="override epochs (update-budget matching)")
    ap.add_argument("--warmup", type=int, default=None, help="override beta_warmup_update_state")
    ap.add_argument("--lr", type=float, default=None, help="override learning rate (sensitivity runs only)")
    ap.add_argument("--T", type=float, default=None, help="smoke test: truncate train/eval sets")
    args = ap.parse_args()

    variant = ("_ystd" if args.ystd else "") + (f"_ep{args.epochs}" if args.epochs else "") + (f"_wu{args.warmup}" if args.warmup else "") + (f"_lr{args.lr:g}" if args.lr else "")
    tag = f"{args.model}{variant}_s{args.seed}" + ("_smoke" if args.T else "")
    cfg_dir = write_configs(args.ds, args.seed, HERE / "configs" / args.ds / tag)
    if args.epochs or args.warmup or args.lr:
        c = json.loads((cfg_dir / "common.json").read_text())
        if args.epochs:
            c["train"]["epochs"] = args.epochs
        if args.warmup:
            c["train"]["beta_warmup_update_state"] = args.warmup
        if args.lr:
            c["train"]["lr"] = args.lr
        c["_variant"] = variant
        (cfg_dir / "common.json").write_text(json.dumps(c, indent=2))
    FaithfulTrainer.y_standardize = bool(args.ystd)
    if args.T:
        c = json.loads((cfg_dir / "common.json").read_text())
        c["train"]["T"] = args.T
        c["eval"]["T_eval"] = args.T
        c["train"]["epochs"] = 1
        (cfg_dir / "common.json").write_text(json.dumps(c, indent=2))

    t0 = time.time()
    tr = FaithfulTrainer(config_path=cfg_dir, model_list=[args.model], auto_gen=False,
                         save_dir=str(HERE / "results" / args.ds / tag), data_set=args.ds)
    out = tr.train()
    run = out[args.model].runs[args.seed]
    tm = run.test_metrics
    summ = {k: tm[k] for k in ("mse", "rmse", "nll_pt", "var_tot", "cov1", "cov2")}
    if args.ystd:
        m, sd = target_stats(args.ds)
        summ["y_mean"], summ["y_std"] = m, sd
        summ["mse_raw"] = summ["mse"] * sd ** 2
        summ["nll_pt_raw"] = summ["nll_pt"] + __import__("math").log(sd)
    summ.update(ds=args.ds, model=args.model, variant=variant, seed=args.seed, wall_s=time.time() - t0,
                save_folder=str(tr.save_folder))
    (HERE / "results" / args.ds / tag / "summary.json").write_text(json.dumps(summ, indent=2))
    print("[faithful] done", json.dumps(summ))


if __name__ == "__main__":
    main()
