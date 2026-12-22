"""Single entry point that reproduces every Jena Climate result in the paper.

Stages (run all with --stage all, or one at a time):

  train   Trains all 7 models for all 25 seeds (0, 100, ..., 2400) with the original settings.
          This is the exact code path of the original `main.py --exp jena_climate`
          (legacy/main.py): utils.gen_config_jena_climate writes the configs and
          training.trainer.Trainer trains every model in configs/jena_climate for every
          seed in common.json. Outputs go to results/jena_climate/seed_<s>/<model>/.
          The original runs used a CUDA GPU (bf16 autocast, torch.compile); on CPU the code
          runs but losses are not bit-identical to the GPU runs.

  eval    Scores saved checkpoints on the test split with the repo's own evaluation
          (Trainer.eval_regression_stateful / eval_regression_static). By default the
          documented cleaning is applied: raw input values <= -9000 (the -9999 error code
          that appears in 'wv (m/s)' and 'max. wv (m/s)', all inside the test split) are set
          to 0 before standardisation, with the training-split normalisation unchanged.
          --no-clean reproduces the original (uncleaned) numbers.
          The run config of each checkpoint is rebuilt from the config generator plus the
          seed; if a run_cfg.json is saved next to the checkpoint it is compared field by
          field and the run stops on any difference.

  report  Builds the paper's Jena outputs from the eval results: the representative-seed
          temporal table, the 25-seed summary and Figures 5a/5b (utils/gen_multi_seed_figs.py),
          and the single-seed figures for the representative seed
          (utils/gen_single_seed_figs.py), with the paper's figure file names.

Examples
  python reproduce_jena.py --stage eval --ckpt checkpoints/jena_climate --workers 4
  python reproduce_jena.py --stage report
  python reproduce_jena.py --stage all              # retrains from scratch first (GPU advised)
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))

SEEDS = [100 * n for n in range(25)]
MODELS = ["LT_structured", "LT_unstructured", "DSSM", "VRNN", "MC-DO", "DeepEns", "BBB"]
STATEFUL = {"LT_structured", "LT_unstructured", "DSSM", "VRNN"}
IGNORE_KEYS = {"run_seed", "seeds", "test_param_count", "total_param_count"}
SENTINEL = -9000.0


# ----------------------------------------------------------------------------- configs
def generated_run_cfgs() -> dict:
    """Run configs exactly as the original pipeline builds them (config generator + Trainer merge)."""
    from utils.gen_config_jena_climate import create_jena_climate_config_json
    from training.trainer import Trainer
    cwd = os.getcwd(); os.chdir(REPO)
    try:
        cfg_dir = create_jena_climate_config_json(out_dir=tempfile.mkdtemp())
        tr = Trainer(config_path=cfg_dir, auto_gen=False, save_dir=None, data_set="jena_climate")
    finally:
        os.chdir(cwd)
    return {k: dict(vars(v)) for k, v in tr.run_cfgs.items()}


def _same(a, b) -> bool:
    if isinstance(a, float) and isinstance(b, float) and math.isnan(a) and math.isnan(b):
        return True
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def compare_with_saved(gen: dict, saved_path: Path) -> list:
    saved = json.loads(saved_path.read_text())  # json accepts the NaN / Infinity the trainer writes
    diffs = []
    for k in sorted(set(saved) | set(gen)):
        if k in IGNORE_KEYS or k.startswith("timing/"):
            continue
        if not _same(saved.get(k, "<missing>"), gen.get(k, "<missing>")):
            diffs.append((k, saved.get(k, "<missing>"), gen.get(k, "<missing>")))
    return diffs


# ----------------------------------------------------------------------------- train
def stage_train(seeds, models):
    """Same calls as legacy/main.py::jena_climate_exp. Only --seeds/--models can narrow the run."""
    from utils.gen_config_jena_climate import create_jena_climate_config_json
    from training.trainer import Trainer
    os.chdir(REPO)
    cfg_dir = create_jena_climate_config_json(out_dir="configs/jena_climate")
    trainer = Trainer(config_path=cfg_dir, auto_gen=False, save_dir="results", data_set="jena_climate")
    for k in list(trainer.run_cfgs):
        if k not in models:
            del trainer.run_cfgs[k]
        else:
            trainer.run_cfgs[k].seeds = [s for s in trainer.run_cfgs[k].seeds if s in seeds]
    trainer.train()
    print("training done; checkpoints are under", trainer.save_folder)


# ----------------------------------------------------------------------------- eval
def eval_one(ckpt_dir: Path, out_dir: Path, model: str, seed: int, clean: bool):
    import numpy as np
    import torch
    os.chdir(REPO)
    import data.jena_climate as jc
    if clean:
        orig_iter = jc.JenaClimate.__iter__

        def clean_iter(self):
            m = torch.as_tensor(self.train_stats.mean); s = torch.as_tensor(self.train_stats.std)
            for b in orig_iter(self):
                X = b[0]; raw = X * s + m; bad = raw <= SENTINEL
                if bad.any():
                    X = torch.where(bad, (0 - m) / s, X).to(X.dtype); clean_iter.n += int(bad.sum())
                yield (X,) + tuple(b[1:])
        clean_iter.n = 0
        jc.JenaClimate.__iter__ = clean_iter
    from training.trainer import Trainer
    from utils.model_builders import build_model_from_cfg

    cfg = generated_run_cfgs()[model]
    cfg["run_seed"] = seed
    saved = ckpt_dir / "run_cfg.json"
    if saved.exists():
        d = compare_with_saved(cfg, saved)
        if d:
            raise SystemExit(f"{ckpt_dir}: generated config differs from saved run_cfg.json: {d}")
    cfg = SimpleNamespace(**cfg)
    sd = torch.load(ckpt_dir / "model.pt", map_location="cpu", weights_only=False)
    state = {k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}
    net = build_model_from_cfg(vars(cfg))
    missing, unexpected = net.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise SystemExit(f"{ckpt_dir}: state dict mismatch missing={missing} unexpected={unexpected}")
    if cfg.double:
        net = net.double()
    tr = Trainer.__new__(Trainer); tr.exp_name = cfg.experiment
    torch.manual_seed(int(cfg.seed_eval)); np.random.seed(int(cfg.seed_eval))
    fn = tr.eval_regression_stateful if model in STATEFUL else tr.eval_regression_static
    out_dir.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        out = fn(net, out_dir, eval_cfg=cfg)
    meta = {"model": model, "seed": seed, "cleaned": clean,
            "cleaned_values": int(getattr(jc.JenaClimate.__iter__, "n", 0)),
            **{k: float(out[k]) for k in ("mse", "nll_pt", "nll_set", "cov1", "cov2") if k in out}}
    (out_dir / "eval_meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


def stage_eval(ckpt_root: Path, out_root: Path, seeds, models, clean: bool, workers: int):
    jobs = []
    for s in seeds:
        for m in models:
            c = ckpt_root / f"seed_{s}" / m
            o = out_root / f"seed_{s}" / m
            if not (c / "model.pt").exists():
                print("missing checkpoint", c); continue
            if (o / "test_metrics.npz").exists():
                continue
            jobs.append((s, m, c, o))
    print(f"{len(jobs)} evaluations to run with {workers} workers")
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    running = []
    while jobs or running:
        while jobs and len(running) < workers:
            s, m, c, o = jobs.pop(0)
            cmd = [sys.executable, str(Path(__file__).resolve()), "--stage", "eval-one", "--ckpt", str(c),
                   "--out", str(o), "--model", m, "--seed", str(s)] + ([] if clean else ["--no-clean"])
            o.mkdir(parents=True, exist_ok=True)
            running.append((subprocess.Popen(cmd, env=env, stdout=open(o / "eval.log", "w"), stderr=subprocess.STDOUT), s, m))
        for p in list(running):
            if p[0].poll() is not None:
                running.remove(p); print(f"seed {p[1]} {p[2]}: exit {p[0].returncode}")
        import time; time.sleep(2)


# ----------------------------------------------------------------------------- report
PAPER_LABEL = {"LT_structured": "LT (Structured)", "LT_unstructured": "LT (Unstructured)", "DSSM": "DSSM",
               "VRNN": "VRNN", "MC-DO": "MC-Dropout", "DeepEns": "Deep Ensembles", "BBB": "BBB"}


def temporal_table(seed_dir: Path) -> dict:
    """Paper table tab:single_seed_temporal (definitions from utils/gen_single_seed_figs.py: upper-tail 1% trim with
    np.quantile(method='higher'); trimmed median = median of kept steps; % of steps ranked 1st / 2nd or better)."""
    import numpy as np
    ser = {}
    for m in MODELS:
        f = seed_dir / m / "test_metrics.npz"
        if f.exists():
            z = np.load(f)
            ser[m] = {k: z[f"series__{k}_pt"].reshape(len(z[f"series__{k}_pt"]), -1).mean(1) for k in ("nll", "mse")}
    out = {}
    for metric in ("nll", "mse"):
        names = list(ser); X = np.stack([ser[n][metric] for n in names], 1)
        order = np.argsort(X, 1); R = np.empty_like(order)
        np.put_along_axis(R, order, np.arange(1, X.shape[1] + 1)[None].repeat(len(X), 0), 1)
        for j, n in enumerate(names):
            a = X[:, j]; q = np.quantile(a, 0.99, method="higher"); k = a[a <= q]
            out.setdefault(n, {})[metric] = dict(mean=float(a.mean()), trim_mean=float(k.mean()),
                                                 median=float(np.median(a)), trim_median=float(np.median(k)),
                                                 rank1=float(np.mean(R[:, j] == 1) * 100), rank2=float(np.mean(R[:, j] <= 2) * 100))
    return out


def _subset_seed_dir(seed_dir: Path, keep, dst: Path) -> Path:
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True)
    for m in keep:
        shutil.copytree(seed_dir / m, dst / m)  # copies: the metrics loader does not follow symlinked folders
    return dst


def stage_report(eval_root: Path, out: Path):
    import numpy as np
    from utils.gen_multi_seed_figs import AggConfig, gen_multi_seed_report, build_per_seed_rows, list_seed_dirs, pick_representative_seed
    from utils.gen_single_seed_figs import gen_single_seed_fig
    out.mkdir(parents=True, exist_ok=True)

    # 25-seed summary, representative seed, Figs 5a/5b. Settings as in the paper (Metrics and Evaluation):
    # representative seed = LT-Structured run whose temporal mean NLL is closest to the median across seeds;
    # catastrophic failure = max per-step NLL > 1e6.
    agg_dir = out / "multi_seed"
    cfg = AggConfig(main_path=eval_root, out_dir=agg_dir, primary_pick_metric="nll_set", max_reasonable=1e12,
                    rep_model="LT-Structured", rep_metric="nll_set", trimmed_mean_pct=5.0, show_titles=False,
                    make_global_plots=False, make_single_model_plots=False, make_conditional_nll_plots=True,
                    conditional_bins=10, conditional_use_log_x=True, conditional_use_log_y=True,
                    make_lt_favorable_table=True, failure_metric="nll_set", failure_nll_threshold=1e6,
                    stability_metric="nll_set", save_plots=True, save_formats=("png", "pdf"), run_single_seed_plots=False)
    summary = gen_multi_seed_report(cfg)
    rows = build_per_seed_rows(list_seed_dirs(eval_root), cfg)
    rep = pick_representative_seed(rows, cfg.rep_model, cfg.rep_metric)
    (out / "representative_seed.txt").write_text(str(rep))
    print("representative seed:", rep)

    # representative-seed table, and the same table for every seed (for traceability)
    tables = {int(p.name.split("_")[1]): temporal_table(p) for p in sorted(eval_root.glob("seed_*"))}
    (out / "temporal_tables_all_seeds.json").write_text(json.dumps(tables, indent=1))
    t = tables[rep]
    lines = [f"Representative seed {rep}: temporal statistics over all eval steps",
             "metric  model               mean      trim_mean  median    trim_median  %rank1  %rank<=2"]
    for metric in ("nll", "mse"):
        for m in MODELS:
            if m in t:
                r = t[m][metric]
                lines.append(f"{metric.upper():6s}  {PAPER_LABEL[m]:18s}  {r['mean']:<9.4g} {r['trim_mean']:<10.4g} {r['median']:<9.4g} "
                             f"{r['trim_median']:<12.4g} {r['rank1']:<7.1f} {r['rank2']:.1f}")
    (out / f"table_single_seed_temporal_seed_{rep}.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    # single-seed figures (paper file names). Overlays plot every model in the folder, so each figure set
    # is made from a folder holding the models shown in the paper's version of that figure.
    seed_dir = eval_root / f"seed_{rep}"
    figs = out / "figures"; figs.mkdir(exist_ok=True)
    work = out / "_fig_work"
    sets = [  # (prefix, models, window, robust y-limits, dB)
        ("fig_main", ["LT_structured", "VRNN", "DSSM"], (3000, 11000), True, True),
        ("full", ["LT_structured", "VRNN", "DSSM"], (None, None), False, True),
        ("full_clip", ["LT_structured", "VRNN", "DSSM"], (None, None), True, True),
        ("lt_comp", ["LT_structured", "LT_unstructured"], (None, None), False, True),
        ("lt_comp_clip", ["LT_structured", "LT_unstructured"], (None, None), True, True),
        ("all", MODELS, (None, None), False, True),
    ]
    for prefix, keep, (a, b), robust, db in sets:
        sd = _subset_seed_dir(seed_dir, keep, work / prefix / f"seed_{rep}")
        od = work / prefix / "_figs"
        gen_single_seed_fig(seed_dir=sd, save=True, out_dir=od, use_db=db, take_dy=0, pick_model=None,
                            primary_pick_metric="nll_set", max_reasonable=1e6, make_all_single_models=False,
                            show_titles=False, robust_ylim=robust, robust_pct=(0.0, 99.5), pin_outliers=True,
                            horizontal_ylabel=True, t_start=a, t_stop=b, max_points=50_000)
    paper_names = {
        f"fig_2_overlay__mean_truth_seed_{rep}.png": ("fig_main", "overlay__mean_truth.png"),
        f"fig_3a_rank_grid__nll__top3_seed_{rep}.png": ("fig_main", "rank_grid__nll__top3.png"),
        f"fig_3b_rank_grid__mse__top3_seed_{rep}.png": ("fig_main", "rank_grid__mse__top3.png"),
        "full_overlay__mean_truth.png": ("full", "overlay__mean_truth.png"),
        "full_overlay__mean_truth_clip.png": ("full_clip", "overlay__mean_truth.png"),
        "full_overlay__var_ale_db.png": ("full", "overlay__var_ale.png"),
        "full_overlay__var_epi_db.png": ("full", "overlay__var_epi.png"),
        "full_overlay__var_tot_db.png": ("full", "overlay__var_tot.png"),
        "full_overlay__mse_pt_db.png": ("full", "overlay__mse_pt.png"),
        "full_overlay__nll_pt.png": ("full", "overlay__nll_pt.png"),
        "full_overlay__nll_pt_clip.png": ("full_clip", "overlay__nll_pt.png"),
        "lt_comp_overlay__mean_truth.png": ("lt_comp", "overlay__mean_truth.png"),
        "lt_comp_overlay__mean_truth_clip.png": ("lt_comp_clip", "overlay__mean_truth.png"),
        "lt_comp_overlay__var_ale_db.png": ("lt_comp", "overlay__var_ale.png"),
        "lt_comp_overlay__var_epi_db.png": ("lt_comp", "overlay__var_epi.png"),
        "lt_comp_overlay__var_tot_db.png": ("lt_comp", "overlay__var_tot.png"),
        "lt_comp_overlay__mse_pt_db.png": ("lt_comp", "overlay__mse_pt.png"),
        "lt_comp_overlay__nll_pt.png": ("lt_comp", "overlay__nll_pt.png"),
        "lt_comp_overlay__nll_pt_clip.png": ("lt_comp_clip", "overlay__nll_pt.png"),
        "calib__mse_given_var.png": ("all", "calib__mse_given_var.png"),
        "calib__pit_hist.png": ("all", "calib__pit_hist.png"),
    }
    made = {}
    for dst, (prefix, src) in paper_names.items():
        f = work / prefix / "_figs" / src
        if f.exists():
            shutil.copy(f, figs / dst); made[dst] = str(f.relative_to(out))
        else:
            made[dst] = "NOT PRODUCED"
    for f in agg_dir.rglob("*.png"):
        if "seed_ccdf" in f.name and "nll_pt" in f.name:
            shutil.copy(f, figs / "fig_5a_seed_ccdf_series__nll_pt_max.png")
        if "failure_rate_severity" in f.name and f.name.endswith("_rate.png"):
            shutil.copy(f, figs / "fig_5b_seed_failure_rate_severity_thr_1e+06_rate.png")
    (out / "figure_map.json").write_text(json.dumps(made, indent=1))
    print("figures written to", figs)


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["all", "train", "eval", "report", "eval-one", "check-configs"], default="all")
    ap.add_argument("--ckpt", default=None, help="checkpoint root (seed_<s>/<model>/model.pt); default: results/jena_climate after 'train', else checkpoints/jena_climate")
    ap.add_argument("--out", default=None)
    ap.add_argument("--eval-root", default=None, help="default results/jena_climate_eval_clean (or _eval_raw with --no-clean)")
    ap.add_argument("--report-dir", default="results/jena_climate_report")
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--model"); ap.add_argument("--seed", type=int)
    ap.add_argument("--no-clean", action="store_true", help="evaluate without the -9999 cleaning (original numbers)")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    seeds = [int(s) for s in a.seeds.split(",")]; models = a.models.split(",")
    eval_root = Path(a.eval_root) if a.eval_root else REPO / ("results/jena_climate_eval_raw" if a.no_clean else "results/jena_climate_eval_clean")

    if a.stage == "eval-one":
        eval_one(Path(a.ckpt), Path(a.out), a.model, a.seed, clean=not a.no_clean); return
    if a.stage == "check-configs":
        root = Path(a.ckpt or REPO / "checkpoints/jena_climate"); gen = generated_run_cfgs(); n = bad = 0
        for f in sorted(root.glob("seed_*/*/run_cfg.json")):
            g = dict(gen[f.parent.name]); g["run_seed"] = int(f.parent.parent.name.split("_")[1])
            d = compare_with_saved(g, f); n += 1; bad += bool(d)
            print(f.parent.parent.name, f.parent.name, "IDENTICAL" if not d else d)
        print(f"{n - bad} of {n} saved run configs identical to the generated ones"); return
    if a.stage in ("all", "train"):
        stage_train(seeds, models)
    if a.stage in ("all", "eval"):
        ckpt = Path(a.ckpt) if a.ckpt else (REPO / "results/jena_climate" if a.stage == "all" else REPO / "checkpoints/jena_climate")
        stage_eval(ckpt, eval_root, seeds, models, clean=not a.no_clean, workers=a.workers)
    if a.stage in ("all", "report"):
        stage_report(eval_root, REPO / a.report_dir)


if __name__ == "__main__":
    main()
