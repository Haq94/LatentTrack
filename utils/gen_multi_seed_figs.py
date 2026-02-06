# utils/gen_multi_seed_figs.py
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

from utils.metrics_loader import MetricsLoader, RunRecord

# Optional: auto-generate single-seed plots for the representative seed
# from utils.gen_single_seed_figs import gen_single_seed_fig


# =========================
# STYLE
# =========================
FIG_DPI = 300
TITLE_FONTSIZE = 12
LABEL_FONTSIZE = 11
TICK_FONTSIZE = 9
LEGEND_FONTSIZE = 9
GRID_ALPHA = 0.25

MODEL_COLORS: Dict[str, str] = {
    "LT-Structured": "#1f77b4",
    "LT-Unstructured": "#2ca02c",
    "VRNN": "#d62728",
    "DSSM": "#ff7f0e",
    "MC-DO": "#9467bd",
    "DeepEns": "#8c564b",
    "BBB": "#e377c2",
    "DetMLP": "#7f7f7f",
    "MLP": "#7f7f7f",
}

MODEL_ALIASES: Dict[str, str] = {
    "LatentTrack-Structured": "LT-Structured",
    "LatentTrack Structured": "LT-Structured",
    "LT_structured": "LT-Structured",
    "LT_unstructured": "LT-Unstructured",
    "LatentTrack": "LT-Structured",
    "MC Dropout": "MC-DO",
    "Deep Ensemble": "DeepEns",
    "Bayes-by-Backprop": "BBB",
}

# Nice paper labels
METRIC_LABELS: Dict[str, str] = {
    "mse": r"$\mathrm{MSE}$",
    "nll_pt": r"$\mathrm{NLL}$",
    "nll_set": r"$\mathrm{NLL}$",
    "cov1": r"$\mathrm{Cov}_{1\sigma}$",
    "cov2": r"$\mathrm{Cov}_{2\sigma}$",
    # If stored values are variances, labels are still fine for plotting.
    "var_ale": r"$\sigma_{\mathrm{Ale}}$",
    "var_epi": r"$\sigma_{\mathrm{Epi}}$",
    "var_tot": r"$\sigma_{\mathrm{Total}}$",
}

# Optional: pretty titles (only used if show_titles=True)
METRIC_TITLES: Dict[str, str] = {
    "mse": "MSE",
    "nll_pt": "NLL (point)",
    "nll_set": "NLL",
    "cov1": "Coverage (1σ)",
    "cov2": "Coverage (2σ)",
    "var_ale": "Aleatoric uncertainty",
    "var_epi": "Epistemic uncertainty",
    "var_tot": "Total uncertainty",
}


def _apply_mpl_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": FIG_DPI,
            "axes.titlesize": TITLE_FONTSIZE,
            "axes.labelsize": LABEL_FONTSIZE,
            "xtick.labelsize": TICK_FONTSIZE,
            "ytick.labelsize": TICK_FONTSIZE,
            "legend.fontsize": LEGEND_FONTSIZE,
        }
    )


def _get_model_color(model: str) -> str:
    m = MODEL_ALIASES.get(model, model)
    if m in MODEL_COLORS:
        return MODEL_COLORS[m]
    cmap = plt.get_cmap("tab20")
    return cmap(abs(hash(m)) % 20)


def _sorted_models(models: List[str]) -> List[str]:
    priority = [
        "LT-Structured",
        "LT-Unstructured",
        "VRNN",
        "DSSM",
        "MC-DO",
        "DeepEns",
        "BBB",
        "DetMLP",
        "MLP",
    ]
    pri = {m: i for i, m in enumerate(priority)}
    return sorted(models, key=lambda m: (pri.get(m, 999), m))


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _finite_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except Exception:
        return None
    if not np.isfinite(v):
        return None
    return v


def model_name_from_run(r: RunRecord) -> str:
    m = r.meta or {}
    name = str(m.get("model_name", r.run_dir.name))
    return MODEL_ALIASES.get(name, name)


def seed_from_seed_dir(seed_dir: Path) -> Optional[int]:
    if seed_dir.name.startswith("seed_"):
        try:
            return int(seed_dir.name.split("_", 1)[1])
        except Exception:
            return None
    return None


# =========================
# SELECTION: best run per model (per seed)
# =========================
def pick_best_by_model(
    runs: List[RunRecord],
    primary: str = "nll_set",
    secondary: str = "nll_pt",
    fallback: str = "mse",
    max_reasonable: Optional[float] = 1e12,
) -> Dict[str, RunRecord]:
    """
    Robust best-run selection per model within ONE seed directory.
    (If there is only one run per model, this is effectively identity.)
    """

    def score_of(r: RunRecord) -> Optional[float]:
        for k in (primary, secondary, fallback):
            v = _finite_float(r.test.get(k, None))
            if v is None:
                continue
            if max_reasonable is not None and v > max_reasonable:
                continue
            return v
        return None

    best: Dict[str, RunRecord] = {}
    for r in runs:
        name = model_name_from_run(r)
        s = score_of(r)

        if name not in best:
            best[name] = r
            continue

        prev = best[name]
        sp = score_of(prev)

        if s is not None and sp is None:
            best[name] = r
        elif s is not None and sp is not None and s < sp:
            best[name] = r

    return best


# =========================
# AGGREGATION
# =========================
@dataclass
class AggConfig:
    main_path: Path
    out_dir: Path

    # selection within seed
    primary_pick_metric: str = "nll_set"
    max_reasonable: float = 1e12

    # representative seed
    rep_model: str = "LT-Structured"
    rep_metric: str = "nll_set"

    # tables/plots
    scalar_keys: Tuple[str, ...] = ("mse", "nll_pt", "nll_set", "cov1", "cov2", "var_ale", "var_epi", "var_tot")

    # plotting controls
    use_log_for: Tuple[str, ...] = ("mse", "var_ale", "var_epi", "var_tot")
    trimmed_mean_pct: float = 5.0

    # plotting toggles
    show_titles: bool = True
    make_single_model_plots: bool = True  # per-model plots across seeds
    make_global_plots: bool = True        # global boxplots + global NLL-vs-MSE scatter

    # Option 1: conditional NLL given MSE quantiles
    make_conditional_nll_plots: bool = True
    conditional_bins: int = 10
    conditional_use_log_y: bool = True  # log y (NLL) for stability
    conditional_use_log_x: bool = True  # log x (MSE) often helpful

    # "favorable to LT" table knobs (robustness/calibration)
    make_lt_favorable_table: bool = True
    cov1_target: float = 0.6826894921370859   # nominal 1σ coverage
    cov2_target: float = 0.9544997361036416   # nominal 2σ coverage
    failure_nll_threshold: float = 1e6        # counts catastrophic likelihood failures
    failure_metric: str = "nll_set"           # which NLL defines failure
    stability_metric: str = "nll_set"         # used for robust-IQR reporting
    prefer_models: Tuple[str, ...] = ("LT-Structured", "LT-Unstructured")

    # saving
    save_plots: bool = True
    save_formats: Tuple[str, ...] = ("png", "pdf")  # any of ("png","pdf")
    save_dpi: int = 200

    # whether to call single-seed plotter on representative seed
    run_single_seed_plots: bool = False

    # =========================
    # Seed-stability plots (Option A/B)
    # =========================
    make_seed_stability_plots: bool = True

    # Prefer series-based "catastrophic" statistic if available (max over time)
    seed_stability_series_key: str = "series__nll_pt"  # preferred
    seed_stability_fallback_scalar_key: str = "nll_set"  # fallback if series missing

    # How to reduce a series into one seed-level number
    # "max" is best for catastrophic spikes; "q" uses a high quantile like 0.999
    seed_stability_reduce: str = "max"   # {"max","q"}
    seed_stability_q: float = 0.999

    # Option A: CCDF (survival curve) settings
    ccdf_num_thresholds: int = 180
    ccdf_clip_min: float = 1e-12  # avoid log(0)
    ccdf_use_loglog: bool = True

    # Option B: failure threshold for rate + severity (if None uses failure_nll_threshold)
    seed_failure_threshold: Optional[float] = None



def list_seed_dirs(main_path: Path) -> List[Path]:
    return sorted([p for p in main_path.iterdir() if p.is_dir() and p.name.startswith("seed_")])


def load_seed(seed_dir: Path) -> List[RunRecord]:
    return MetricsLoader(results_root=seed_dir).load_all()


def build_per_seed_rows(seed_dirs: List[Path], cfg: AggConfig) -> List[Dict[str, Any]]:
    """
    Produces one row per (seed, model) using the best run per model within that seed.
    """
    rows: List[Dict[str, Any]] = []

    for sd in seed_dirs:
        seed = seed_from_seed_dir(sd)
        runs = load_seed(sd)
        if len(runs) == 0:
            continue

        best = pick_best_by_model(
            runs,
            primary=cfg.primary_pick_metric,
            secondary="nll_pt" if cfg.primary_pick_metric != "nll_pt" else "nll_set",
            fallback="mse",
            max_reasonable=cfg.max_reasonable,
        )

        for model, r in best.items():
            d: Dict[str, Any] = {
                "seed": seed,
                "seed_dir": str(sd),
                "model": model,
                "run_dir": str(r.run_dir),
            }
            for k in cfg.scalar_keys:
                d[k] = r.test.get(k, None)
            rows.append(d)

    return rows


def _trimmed_mean(x: np.ndarray, pct: float) -> float:
    if x.size == 0:
        return float("nan")
    pct = float(pct)
    if pct <= 0:
        return float(np.mean(x))
    lo = np.percentile(x, pct)
    hi = np.percentile(x, 100.0 - pct)
    y = x[(x >= lo) & (x <= hi)]
    if y.size == 0:
        return float(np.mean(x))
    return float(np.mean(y))


def aggregate_by_model(
    per_seed_rows: List[Dict[str, Any]],
    cfg: AggConfig,
    sort_by: str = "nll_set",
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, np.ndarray]]]:
    models = sorted(set(str(r["model"]) for r in per_seed_rows))
    models = _sorted_models(models)

    raw: Dict[str, Dict[str, List[float]]] = {m: {k: [] for k in cfg.scalar_keys} for m in models}
    seed_set = sorted(set(int(r["seed"]) for r in per_seed_rows if r.get("seed") is not None))

    for r in per_seed_rows:
        m = str(r["model"])
        if m not in raw:
            continue
        for k in cfg.scalar_keys:
            v = _finite_float(r.get(k, None))
            if v is None:
                continue
            raw[m][k].append(v)

    raw_np: Dict[str, Dict[str, np.ndarray]] = {m: {} for m in models}
    for m in models:
        for k in cfg.scalar_keys:
            raw_np[m][k] = np.asarray(raw[m][k], dtype=np.float64)

    # win counts: best (lowest) sort_by per seed
    win_count = {m: 0 for m in models}
    for s in seed_set:
        candidates = [(str(r["model"]), _finite_float(r.get(sort_by, None))) for r in per_seed_rows if r.get("seed") == s]
        candidates = [(m, v) for (m, v) in candidates if v is not None]
        if not candidates:
            continue
        m_best, _ = min(candidates, key=lambda t: t[1])
        if m_best in win_count:
            win_count[m_best] += 1

    agg_rows: List[Dict[str, Any]] = []
    for m in models:
        row: Dict[str, Any] = {"model": m, "n": int(len(raw_np[m][sort_by]))}
        for k in cfg.scalar_keys:
            x = raw_np[m][k]
            x = x[np.isfinite(x)]
            if x.size == 0:
                row[f"{k}_mean"] = None
                row[f"{k}_median"] = None
                row[f"{k}_std"] = None
                row[f"{k}_q25"] = None
                row[f"{k}_q75"] = None
                row[f"{k}_iqr"] = None
                row[f"{k}_tmean"] = None
                continue

            q25 = float(np.percentile(x, 25))
            q75 = float(np.percentile(x, 75))
            row[f"{k}_mean"] = float(np.mean(x))
            row[f"{k}_median"] = float(np.median(x))
            row[f"{k}_std"] = float(np.std(x))
            row[f"{k}_q25"] = q25
            row[f"{k}_q75"] = q75
            row[f"{k}_iqr"] = float(q75 - q25)
            row[f"{k}_tmean"] = _trimmed_mean(x, cfg.trimmed_mean_pct)

        row["win_count"] = int(win_count.get(m, 0))
        row["win_rate"] = float(win_count.get(m, 0) / max(1, len(seed_set)))
        agg_rows.append(row)

    def _sort_key(r: Dict[str, Any]) -> float:
        v = r.get(f"{sort_by}_median", None)
        return float(v) if v is not None else float("inf")

    agg_rows.sort(key=_sort_key)
    return agg_rows, raw_np

# =========================
# TEMPORAL (PER-SEED) ROBUST AGGREGATION
# =========================

def _series_key_from_metric(metric: str) -> str:
    """
    Convention helper:
      metric="nll_set" -> "series__nll_set"
      metric="mse"     -> "series__mse"
    """
    metric = str(metric).strip()
    if metric.startswith("series__"):
        return metric
    return f"series__{metric}"


def _temporal_reduce_series(x: Any) -> Optional[Dict[str, float]]:
    """
    Reduce a temporal array into robust scalar summaries.
    Returns: dict with median, q25, q75, iqr, mean, std (all finite-only).
    """
    if x is None:
        return None
    a = np.asarray(x, dtype=np.float64).reshape(-1)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None

    q25 = float(np.percentile(a, 25))
    q50 = float(np.percentile(a, 50))
    q75 = float(np.percentile(a, 75))
    return {
        "mean": float(np.mean(a)),
        "std": float(np.std(a)),
        "q25": q25,
        "median": q50,
        "q75": q75,
        "iqr": float(q75 - q25),
    }


def build_per_seed_temporal_rows(
    seed_dirs: List[Path],
    cfg: AggConfig,
    *,
    temporal_metrics: Tuple[str, ...] = ("nll_set", "mse"),
    # If series is missing, fall back to scalar (e.g., r.test["nll_set"])
    allow_scalar_fallback: bool = True,
) -> List[Dict[str, Any]]:
    """
    Produces one row per (seed, model) where each metric is reduced over *time* first
    (median/IQR/etc), i.e. robust within-seed aggregation.

    Output keys per metric:
      <metric>__median, <metric>__iqr, <metric>__q25, <metric>__q75, <metric>__mean, <metric>__std
    """
    rows: List[Dict[str, Any]] = []

    for sd in seed_dirs:
        seed = seed_from_seed_dir(sd)
        runs = load_seed(sd)
        if not runs:
            continue

        # pick best run per model within seed (consistent with your existing tables)
        best = pick_best_by_model(
            runs,
            primary=cfg.primary_pick_metric,
            secondary="nll_pt" if cfg.primary_pick_metric != "nll_pt" else "nll_set",
            fallback="mse",
            max_reasonable=cfg.max_reasonable,
        )

        for model, r in best.items():
            d: Dict[str, Any] = {
                "seed": seed,
                "seed_dir": str(sd),
                "model": str(model),
                "run_dir": str(r.run_dir),
            }

            for metric in temporal_metrics:
                series_key = _series_key_from_metric(metric)
                series = r.test.get(series_key, None)

                stats = _temporal_reduce_series(series)

                # Fallback: if there is no series array, reduce the scalar as a degenerate "series"
                # (not ideal, but keeps table complete).
                if stats is None and allow_scalar_fallback:
                    v = _finite_float(r.test.get(metric, None))
                    if v is not None:
                        stats = {
                            "mean": float(v),
                            "std": 0.0,
                            "q25": float(v),
                            "median": float(v),
                            "q75": float(v),
                            "iqr": 0.0,
                        }

                # store
                if stats is None:
                    d[f"{metric}__mean"] = None
                    d[f"{metric}__std"] = None
                    d[f"{metric}__q25"] = None
                    d[f"{metric}__median"] = None
                    d[f"{metric}__q75"] = None
                    d[f"{metric}__iqr"] = None
                else:
                    d[f"{metric}__mean"] = stats["mean"]
                    d[f"{metric}__std"] = stats["std"]
                    d[f"{metric}__q25"] = stats["q25"]
                    d[f"{metric}__median"] = stats["median"]
                    d[f"{metric}__q75"] = stats["q75"]
                    d[f"{metric}__iqr"] = stats["iqr"]

            rows.append(d)

    return rows


def aggregate_temporal_seed_table(
    per_seed_temporal_rows: List[Dict[str, Any]],
    *,
    metrics: Tuple[str, ...] = ("nll_set", "mse"),
    win_rate_metric: str = "nll_set",
) -> List[Dict[str, Any]]:
    """
    Aggregates the per-(seed,model) temporal summaries into per-model seed-level stats.

    For each model, we compute statistics *across seeds* of:
      - seed-median (median across time within each seed)
      - seed-IQR    (IQR across time within each seed)

    Output per model includes:
      - win_rate (fraction of seeds where model has best (lowest) win_rate_metric__median)
      - for each metric: median_of_seed_medians, iqr_of_seed_medians, q25/q50/q75, mean, var
      - for each metric: median_of_seed_iqrs, iqr_of_seed_iqrs, q25/q50/q75, mean, var
    """
    # collect models and seeds
    models = _sorted_models(sorted(set(str(r["model"]) for r in per_seed_temporal_rows)))
    seeds = sorted(set(int(r["seed"]) for r in per_seed_temporal_rows if r.get("seed") is not None))

    # win counts by "best seed-median" of chosen metric
    win_count = {m: 0 for m in models}
    key_win = f"{win_rate_metric}__median"

    for s in seeds:
        cand: List[Tuple[str, float]] = []
        for r in per_seed_temporal_rows:
            if r.get("seed") != s:
                continue
            m = str(r["model"])
            v = r.get(key_win, None)
            if v is None:
                continue
            v = _finite_float(v)
            if v is None:
                continue
            cand.append((m, float(v)))
        if not cand:
            continue
        m_best, _ = min(cand, key=lambda t: t[1])
        if m_best in win_count:
            win_count[m_best] += 1

    # helper: compute summary stats across seeds
    def _seed_stats(x: np.ndarray) -> Dict[str, float]:
        x = x[np.isfinite(x)]
        if x.size == 0:
            return {
                "mean": float("nan"),
                "var": float("nan"),
                "median": float("nan"),
                "iqr": float("nan"),
                "q25": float("nan"),
                "q50": float("nan"),
                "q75": float("nan"),
                "n": 0,
            }
        q25 = float(np.percentile(x, 25))
        q50 = float(np.percentile(x, 50))
        q75 = float(np.percentile(x, 75))
        return {
            "mean": float(np.mean(x)),
            "var": float(np.var(x)),
            "median": q50,
            "iqr": float(q75 - q25),
            "q25": q25,
            "q50": q50,
            "q75": q75,
            "n": int(x.size),
        }

    # aggregate per model
    out_rows: List[Dict[str, Any]] = []
    denom = max(1, len(seeds))

    for m in models:
        row: Dict[str, Any] = {"model": m}
        row["n_seeds"] = 0
        row["win_count"] = int(win_count.get(m, 0))
        row["win_rate"] = float(win_count.get(m, 0) / denom)

        # per metric: stats for seed-median and seed-iqr
        for metric in metrics:
            med_list: List[float] = []
            iqr_list: List[float] = []

            for r in per_seed_temporal_rows:
                if str(r["model"]) != m:
                    continue
                vmed = _finite_float(r.get(f"{metric}__median", None))
                viqr = _finite_float(r.get(f"{metric}__iqr", None))
                if vmed is not None:
                    med_list.append(float(vmed))
                if viqr is not None:
                    iqr_list.append(float(viqr))

            med_arr = np.asarray(med_list, dtype=np.float64)
            iqr_arr = np.asarray(iqr_list, dtype=np.float64)

            s_med = _seed_stats(med_arr)
            s_iqr = _seed_stats(iqr_arr)

            row["n_seeds"] = max(row["n_seeds"], int(s_med["n"]))

            # seed-median distribution
            row[f"{metric}__seedmed_mean"] = s_med["mean"]
            row[f"{metric}__seedmed_var"] = s_med["var"]
            row[f"{metric}__seedmed_median"] = s_med["median"]
            row[f"{metric}__seedmed_iqr"] = s_med["iqr"]
            row[f"{metric}__seedmed_q25"] = s_med["q25"]
            row[f"{metric}__seedmed_q50"] = s_med["q50"]
            row[f"{metric}__seedmed_q75"] = s_med["q75"]

            # seed-IQR distribution
            row[f"{metric}__seediqr_mean"] = s_iqr["mean"]
            row[f"{metric}__seediqr_var"] = s_iqr["var"]
            row[f"{metric}__seediqr_median"] = s_iqr["median"]
            row[f"{metric}__seediqr_iqr"] = s_iqr["iqr"]
            row[f"{metric}__seediqr_q25"] = s_iqr["q25"]
            row[f"{metric}__seediqr_q50"] = s_iqr["q50"]
            row[f"{metric}__seediqr_q75"] = s_iqr["q75"]

        out_rows.append(row)

    # sort: best (lowest) by win_rate_metric seed-median median
    sort_key = f"{win_rate_metric}__seedmed_median"
    out_rows.sort(key=lambda r: float(r.get(sort_key, float("inf"))))
    return out_rows

def pick_representative_seed(per_seed_rows: List[Dict[str, Any]], rep_model: str, rep_metric: str) -> Optional[int]:
    rep_model = MODEL_ALIASES.get(rep_model, rep_model)

    vals: List[Tuple[int, float]] = []
    for r in per_seed_rows:
        if str(r["model"]) != rep_model:
            continue
        seed = r.get("seed", None)
        v = _finite_float(r.get(rep_metric, None))
        if seed is None or v is None:
            continue
        vals.append((int(seed), float(v)))

    if not vals:
        return None

    arr = np.asarray([v for (_, v) in vals], dtype=np.float64)
    med = float(np.median(arr))
    seed_rep, _ = min(vals, key=lambda sv: abs(sv[1] - med))
    return int(seed_rep)


# =========================
# SAVE TABLES
# =========================
def save_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, indent=2))


def save_csv(path: Path, rows: List[Dict[str, Any]]) -> None:
    import csv

    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


# =========================
# FIG SAVE / DISPLAY
# =========================
def _metric_label(metric: str) -> str:
    return METRIC_LABELS.get(metric, metric)


def _maybe_title(metric: str) -> str:
    return METRIC_TITLES.get(metric, metric)


def _save_or_show(fig: plt.Figure, cfg: AggConfig, fname_stem: str) -> None:
    """
    Always closes the figure to avoid accumulating windows when running many figs.
    """
    if cfg.save_plots:
        ensure_dir(cfg.out_dir / "figs")
        base = cfg.out_dir / "figs" / fname_stem
        for ext in cfg.save_formats:
            ext = ext.lower().lstrip(".")
            if ext not in ("png", "pdf"):
                continue
            fig.savefig(str(base) + f".{ext}", dpi=cfg.save_dpi, bbox_inches="tight")
    else:
        plt.show()
    plt.close(fig)

def _finite_1d(a: Any) -> np.ndarray:
    x = np.asarray(a)
    x = x.reshape(-1)
    x = x[np.isfinite(x)]
    return x.astype(np.float64, copy=False)


def _seed_stat_from_run(
    r: RunRecord,
    *,
    series_key: str,
    fallback_scalar_key: str,
    reduce: str = "max",
    q: float = 0.999,
) -> Optional[float]:
    """
    Returns one seed-level scalar per run, intended to capture catastrophic behavior.

    Preference:
      1) r.test[series_key] (e.g., series__nll_pt) reduced over time (max or high-quantile)
      2) fallback scalar r.test[fallback_scalar_key] (e.g., nll_set)
    """
    # --- try series ---
    series = r.test.get(series_key, None)
    if series is not None:
        x = _finite_1d(series)
        if x.size > 0:
            reduce = str(reduce).lower().strip()
            if reduce == "max":
                return float(np.max(x))
            if reduce in ("q", "quantile", "percentile"):
                qq = float(q)
                qq = min(max(qq, 0.0), 1.0)
                return float(np.quantile(x, qq))
            # default fallback
            return float(np.max(x))

    # --- fallback scalar ---
    v = _finite_float(r.test.get(fallback_scalar_key, None))
    if v is not None:
        return float(v)

    # also try nll_pt if asked fallback is missing
    v2 = _finite_float(r.test.get("nll_pt", None))
    if v2 is not None:
        return float(v2)

    return None


def _collect_seed_level_metric_by_model(
    seed_dirs: List[Path],
    cfg: AggConfig,
) -> Dict[str, np.ndarray]:
    """
    Collects one scalar per (seed, model): catastrophic seed-level NLL stat.
    Uses the *best run per model* within each seed (same selection logic as tables).
    """
    vals_by_model: Dict[str, List[float]] = {}

    for sd in seed_dirs:
        runs = load_seed(sd)
        if not runs:
            continue

        best = pick_best_by_model(
            runs,
            primary=cfg.primary_pick_metric,
            secondary="nll_pt" if cfg.primary_pick_metric != "nll_pt" else "nll_set",
            fallback="mse",
            max_reasonable=cfg.max_reasonable,
        )

        for model, rr in best.items():
            model = str(model)
            s = _seed_stat_from_run(
                rr,
                series_key=cfg.seed_stability_series_key,
                fallback_scalar_key=cfg.seed_stability_fallback_scalar_key,
                reduce=cfg.seed_stability_reduce,
                q=cfg.seed_stability_q,
            )
            if s is None or not np.isfinite(s):
                continue
            vals_by_model.setdefault(model, []).append(float(s))

    out: Dict[str, np.ndarray] = {}
    for m, arr in vals_by_model.items():
        a = np.asarray(arr, dtype=np.float64)
        a = a[np.isfinite(a)]
        out[m] = a

    return out


def plot_ccdf_seed_stability(
    seed_metric_by_model: Dict[str, np.ndarray],
    cfg: AggConfig,
    *,
    fname_stem: str = "seed_ccdf",
) -> None:
    """
    CCDF / survival curve:
        y(τ) = P(X > τ)
    where X is a seed-level statistic computed from a per-time series
    (e.g., max_t NLL_point(t)).
    """

    # --- inline "pretty" labels (NO $ anywhere here) ---
    series_labels = {
        "series__nll_pt": r"\mathrm{NLL}(t)",
        "series__nll_set": r"\mathrm{NLL}(t)",
        "series__mse": r"\mathrm{MSE}(t)",
    }

    # --- build math fragment for X (NO $ here) ---
    base = series_labels.get(
        cfg.seed_stability_series_key,
        rf"\mathrm{{{cfg.seed_stability_series_key}}}(t)",
    )

    red = str(cfg.seed_stability_reduce).lower().strip()
    if red == "max":
        stat_label = rf"\max_t\, {base}"
    elif red in ("q", "quantile", "percentile"):
        qq = float(cfg.seed_stability_q)
        qq = min(max(qq, 0.0), 1.0)
        stat_label = rf"Q_{{{int(round(100 * qq))}\%}}\!\left({base}\right)"
    else:
        stat_label = rf"\max_t\, {base}"

    # --- models & data range ---
    models = _sorted_models(list(seed_metric_by_model.keys()))
    if not models:
        return

    allx_list = [seed_metric_by_model[m] for m in models if seed_metric_by_model[m].size > 0]
    if not allx_list:
        return

    allx = np.concatenate(allx_list, axis=0)
    allx = allx[np.isfinite(allx)]
    if allx.size < 5:
        return

    xmin = float(np.min(allx))
    xmax = float(np.max(allx))
    if not np.isfinite(xmin) or not np.isfinite(xmax):
        return

    # --- thresholds τ ---
    clip_min = float(cfg.ccdf_clip_min)
    if cfg.ccdf_use_loglog:
        xmin = max(xmin, clip_min)
        xmax = max(xmax, xmin * 1.0001)
        taus = np.logspace(
            np.log10(xmin),
            np.log10(xmax),
            int(cfg.ccdf_num_thresholds),
        )
    else:
        taus = np.linspace(xmin, xmax, int(cfg.ccdf_num_thresholds))

    # --- plot ---
    fig = plt.figure(figsize=(7.6, 4.8))
    ax = fig.gca()

    for m in models:
        x = seed_metric_by_model[m]
        x = x[np.isfinite(x)]
        if x.size == 0:
            continue

        surv = np.array([np.mean(x > t) for t in taus], dtype=np.float64)
        ax.step(
            taus,
            surv,
            where="post",
            linewidth=2.0,
            color=_get_model_color(m),
            label=m,
        )

    ax.grid(alpha=GRID_ALPHA)

    # --- labels (ONLY place where $ is allowed) ---
    ax.set_xlabel(r"$\tau$")
    ax.set_ylabel(rf"$P\!\left({stat_label} > \tau\right)$")

    if cfg.ccdf_use_loglog:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(bottom=1e-3)

    if cfg.show_titles:
        ax.set_title("Seed stability (CCDF)")

    ax.legend(loc="best", ncol=2)
    fig.tight_layout()
    _save_or_show(fig, cfg, fname_stem=fname_stem)




def plot_failure_rate_and_severity(
    seed_metric_by_model: Dict[str, np.ndarray],
    cfg: AggConfig,
    *,
    fname_stem: str = "seed_failure_rate_severity",
    threshold: Optional[float] = None,
    ylabel_metric: Optional[str] = None,
) -> None:
    """
    Generates TWO SEPARATE plots (saved independently):

      1) Failure rate:     P(X > thr)
      2) Failure severity: median(X | X > thr) with q75 whisker
    """

    # --- math-safe labels ---
    series_labels = {
        "series__nll_pt": r"\mathrm{NLL}(t)",
        "series__nll_set": r"\mathrm{NLL}(t)",
        "series__mse": r"\mathrm{MSE}(t)",
    }

    base = series_labels.get(
        cfg.seed_stability_series_key,
        rf"\mathrm{{{cfg.seed_stability_series_key}}}(t)",
    )

    red = str(cfg.seed_stability_reduce).lower().strip()
    if red == "max":
        stat_label = rf"\max_t\, {base}"
    elif red in ("q", "quantile", "percentile"):
        qq = float(cfg.seed_stability_q)
        qq = min(max(qq, 0.0), 1.0)
        stat_label = rf"Q_{{{int(round(100 * qq))}\%}}\!\left({base}\right)"
    else:
        stat_label = rf"\max_t\, {base}"

    # threshold
    thr = float(threshold) if threshold is not None else (
        float(cfg.seed_failure_threshold)
        if cfg.seed_failure_threshold is not None
        else float(cfg.failure_nll_threshold)
    )

    if thr > 0 and np.isfinite(thr):
        exp = int(np.floor(np.log10(thr)))
        mant = thr / (10 ** exp)
        thr_txt = rf"{mant:.1f}\times 10^{{{exp}}}"
    else:
        thr_txt = rf"{thr}"

    models = _sorted_models(list(seed_metric_by_model.keys()))
    if not models:
        return

    fail_rates, sev_med, sev_q75, ns, nfail = [], [], [], [], []

    for m in models:
        x = seed_metric_by_model[m]
        x = x[np.isfinite(x)]
        n = x.size
        ns.append(n)

        if n == 0:
            fail_rates.append(np.nan)
            sev_med.append(np.nan)
            sev_q75.append(np.nan)
            nfail.append(0)
            continue

        failed = x > thr
        nf = int(np.sum(failed))
        nfail.append(nf)
        fail_rates.append(nf / n)

        if nf > 0:
            xf = x[failed]
            sev_med.append(float(np.median(xf)))
            sev_q75.append(float(np.percentile(xf, 75)))
        else:
            sev_med.append(np.nan)
            sev_q75.append(np.nan)

    xs = np.arange(len(models))
    colors = [_get_model_color(m) for m in models]

    # ============================================================
    # PLOT 1: FAILURE RATE
    # ============================================================
    fig1, ax1 = plt.subplots(figsize=(6.6, 4.4))

    ax1.bar(xs, fail_rates, color=colors, alpha=0.85)
    ax1.set_ylim(0.0, 1.0)
    ax1.set_ylabel(rf"$P\!\left({stat_label} > {thr_txt}\right)$")
    ax1.grid(axis="y", alpha=GRID_ALPHA)
    ax1.set_xticks(xs)
    ax1.set_xticklabels(models, rotation=30, ha="right")

    for i, (fr, nf, n) in enumerate(zip(fail_rates, nfail, ns)):
        if np.isfinite(fr):
            ax1.text(i, min(fr + 0.03, 0.98), f"{nf}/{n}", ha="center", fontsize=8)

    if cfg.show_titles:
        ax1.set_title("Failure rate")

    fig1.tight_layout()
    _save_or_show(fig1, cfg, fname_stem=f"{fname_stem}_rate")

    # ============================================================
    # PLOT 2: FAILURE SEVERITY (CONDITIONAL) — FIXED MARGINS
    # ============================================================

    # only keep models with at least one failure
    keep = [
        i for i, (m, nf) in enumerate(zip(sev_med, nfail))
        if np.isfinite(m) and nf > 0
    ]
    if not keep:
        return

    xs_k = np.arange(len(keep))
    models_k = [models[i] for i in keep]
    colors_k = [colors[i] for i in keep]
    sev_med_k = np.array([sev_med[i] for i in keep], dtype=np.float64)
    sev_q75_k = np.array([sev_q75[i] for i in keep], dtype=np.float64)

    fig2, ax2 = plt.subplots(figsize=(7.2, 4.4))

    ax2.scatter(xs_k, sev_med_k, s=140, color=colors_k, zorder=3)

    for i, (m, q75) in enumerate(zip(sev_med_k, sev_q75_k)):
        if np.isfinite(q75) and q75 > m:
            ax2.plot([i, i], [m, q75], color=colors_k[i], linewidth=3.0, alpha=0.85, zorder=2)

    ax2.set_yscale("log")
    ax2.grid(axis="y", alpha=GRID_ALPHA)

    ax2.set_xticks(xs_k)
    ax2.set_xticklabels(models_k, rotation=20, ha="right")

    # keep label EXACT but give it room
    ax2.set_ylabel(
        r"$\mathrm{median}\!\left(\max_t\,\mathrm{NLL}_{\mathrm{point}}(t)\right)$"
        "\n"
        rf"$\mid\;\max_t\,\mathrm{{NLL}}_{{\mathrm{{point}}}}(t) > {thr_txt}$",
        fontsize=10,
        labelpad=10,
    )

    if cfg.show_titles:
        ax2.set_title("Failure severity (conditional)")

    # IMPORTANT: explicit margins (this fixes your screenshot)
    fig2.subplots_adjust(left=0.22, right=0.98, bottom=0.22, top=0.92)

    _save_or_show(fig2, cfg, fname_stem=f"{fname_stem}_severity")



# =========================
# PLOTS
# =========================
def scatter_metric_vs_metric(
    per_seed_rows: List[Dict[str, Any]],
    cfg: AggConfig,
    x_key: str,
    y_key: str,
    fname_stem: Optional[str] = None,
) -> None:
    """
    Global scatter: one dot = one seed (best run per model within that seed).
    """
    models = _sorted_models(sorted(set(str(r["model"]) for r in per_seed_rows)))

    fig = plt.figure(figsize=(7, 6))
    ax = fig.gca()

    for m in models:
        xs: List[float] = []
        ys: List[float] = []
        for r in per_seed_rows:
            if str(r["model"]) != m:
                continue
            x = _finite_float(r.get(x_key, None))
            y = _finite_float(r.get(y_key, None))
            if x is None or y is None:
                continue
            xs.append(float(x))
            ys.append(float(y))

        if xs:
            ax.scatter(xs, ys, s=35, alpha=0.6, label=m, color=_get_model_color(m))

    ax.grid(alpha=GRID_ALPHA)
    ax.set_xlabel(_metric_label(x_key))
    ax.set_ylabel(_metric_label(y_key))

    # log scaling if requested and feasible
    if x_key in cfg.use_log_for:
        if all(v > 0 for v in [x for r in per_seed_rows for x in [(_finite_float(r.get(x_key, None)) or np.nan)] if np.isfinite(x)]):
            ax.set_xscale("log")
    if y_key in cfg.use_log_for:
        if all(v > 0 for v in [y for r in per_seed_rows for y in [(_finite_float(r.get(y_key, None)) or np.nan)] if np.isfinite(y)]):
            ax.set_yscale("log")

    if cfg.show_titles:
        ax.set_title(f"{_metric_label(y_key)} vs {_metric_label(x_key)} (one dot = one seed)")

    ax.legend(loc="best", markerscale=1.2)
    fig.tight_layout()

    stem = fname_stem or f"scatter_{x_key}_vs_{y_key}"
    _save_or_show(fig, cfg, fname_stem=stem)


def boxplot_metric(raw_by_model: Dict[str, Dict[str, np.ndarray]], metric: str, cfg: AggConfig) -> None:
    models = _sorted_models(list(raw_by_model.keys()))
    data = []
    for m in models:
        x = raw_by_model[m].get(metric, np.asarray([], dtype=np.float64))
        x = x[np.isfinite(x)]
        data.append(x)

    fig = plt.figure(figsize=(10, 4))
    ax = fig.gca()

    ax.boxplot(data, labels=models, showfliers=True, whis=1.5)
    ax.set_xticklabels(models, rotation=25, ha="right")
    ax.grid(axis="y", alpha=GRID_ALPHA)

    ax.set_ylabel(_metric_label(metric))

    # log scale for heavy tails
    if metric in cfg.use_log_for:
        all_pos = True
        for x in data:
            if x.size and np.min(x) <= 0:
                all_pos = False
        if all_pos:
            ax.set_yscale("log")

    if cfg.show_titles:
        t = f"{_maybe_title(metric)} across seeds"
        if metric in cfg.use_log_for and ax.get_yscale() == "log":
            t += " (log scale)"
        ax.set_title(t)

    fig.tight_layout()
    _save_or_show(fig, cfg, fname_stem=f"box_{metric}")


def scatter_nll_vs_mse(per_seed_rows: List[Dict[str, Any]], cfg: AggConfig, nll_key: str = "nll_set", mse_key: str = "mse") -> None:
    models = _sorted_models(sorted(set(str(r["model"]) for r in per_seed_rows)))

    fig = plt.figure(figsize=(7, 6))
    ax = fig.gca()

    for m in models:
        xs = []
        ys = []
        for r in per_seed_rows:
            if str(r["model"]) != m:
                continue
            x = _finite_float(r.get(nll_key, None))
            y = _finite_float(r.get(mse_key, None))
            if x is None or y is None:
                continue
            xs.append(x)
            ys.append(y)

        if xs:
            ax.scatter(xs, ys, s=35, alpha=0.6, label=m, color=_get_model_color(m))

    ax.grid(alpha=GRID_ALPHA)
    ax.set_xlabel(_metric_label(nll_key))
    ax.set_ylabel(_metric_label(mse_key))
    if cfg.show_titles:
        ax.set_title(f"{_metric_label(nll_key)} vs {_metric_label(mse_key)} (one dot = one seed)")
    ax.legend(loc="best", markerscale=1.2)

    fig.tight_layout()
    _save_or_show(fig, cfg, fname_stem=f"scatter_{nll_key}_vs_{mse_key}")


def conditional_nll_by_mse_quantiles(
    per_seed_rows: List[Dict[str, Any]],
    cfg: AggConfig,
    nll_key: str = "nll_set",
    mse_key: str = "mse",
    nbins: Optional[int] = None,
) -> None:
    """
    Option 1:
      Bin seeds by MSE quantiles (global bins), then plot per-model median NLL in each bin
      with IQR bands. This prevents catastrophic NLL outliers from crushing the axis and
      makes "likelihood robustness as a function of error" readable.

    - x-axis: representative MSE per bin (median MSE among points in that bin for that model)
    - y-axis: median NLL among points in that bin for that model
    - shaded: [q25, q75] of NLL within bin for that model
    """
    nbins = int(nbins or cfg.conditional_bins)

    # collect all finite MSE values to define global bins
    all_mse = []
    for r in per_seed_rows:
        v = _finite_float(r.get(mse_key, None))
        if v is not None and v > 0:
            all_mse.append(v)
    if len(all_mse) < max(5, nbins):
        return

    all_mse = np.asarray(all_mse, dtype=np.float64)
    qs = np.linspace(0.0, 1.0, nbins + 1)
    edges = np.quantile(all_mse, qs)
    # de-duplicate edges (can happen if many identical values)
    edges = np.unique(edges)
    if edges.size < 3:
        return

    models = _sorted_models(sorted(set(str(r["model"]) for r in per_seed_rows)))

    fig = plt.figure(figsize=(7.5, 5.5))
    ax = fig.gca()

    for m in models:
        # gather model points
        mse_m = []
        nll_m = []
        for r in per_seed_rows:
            if str(r["model"]) != m:
                continue
            x = _finite_float(r.get(mse_key, None))
            y = _finite_float(r.get(nll_key, None))
            if x is None or y is None:
                continue
            if x <= 0:
                continue
            if y <= 0 and cfg.conditional_use_log_y:
                # if you request log y, skip non-positive NLL
                continue
            mse_m.append(x)
            nll_m.append(y)

        if len(mse_m) == 0:
            continue

        mse_m = np.asarray(mse_m, dtype=np.float64)
        nll_m = np.asarray(nll_m, dtype=np.float64)

        # per-bin stats
        x_centers = []
        y_med = []
        y_q25 = []
        y_q75 = []

        for i in range(edges.size - 1):
            lo = edges[i]
            hi = edges[i + 1]
            if i == edges.size - 2:
                sel = (mse_m >= lo) & (mse_m <= hi)
            else:
                sel = (mse_m >= lo) & (mse_m < hi)

            if not np.any(sel):
                continue

            xs = mse_m[sel]
            ys = nll_m[sel]
            ys = ys[np.isfinite(ys)]
            xs = xs[np.isfinite(xs)]
            if ys.size == 0 or xs.size == 0:
                continue

            x_centers.append(float(np.median(xs)))
            y_med.append(float(np.median(ys)))
            y_q25.append(float(np.percentile(ys, 25)))
            y_q75.append(float(np.percentile(ys, 75)))

        if len(x_centers) < 2:
            continue

        x_centers = np.asarray(x_centers, dtype=np.float64)
        y_med = np.asarray(y_med, dtype=np.float64)
        y_q25 = np.asarray(y_q25, dtype=np.float64)
        y_q75 = np.asarray(y_q75, dtype=np.float64)

        c = _get_model_color(m)
        ax.plot(x_centers, y_med, marker="o", markersize=4, linewidth=1.8, color=c, label=m)
        ax.fill_between(x_centers, y_q25, y_q75, alpha=0.18, color=c)

    ax.grid(alpha=GRID_ALPHA)
    ax.set_xlabel(_metric_label(mse_key) + " (binned by global quantiles)")
    ax.set_ylabel(_metric_label(nll_key) + " (median ± IQR within bin)")

    if cfg.conditional_use_log_x:
        ax.set_xscale("log")
    if cfg.conditional_use_log_y:
        ax.set_yscale("log")

    if cfg.show_titles:
        ax.set_title(f"Conditional {_metric_label(nll_key)} vs {_metric_label(mse_key)} (median ± IQR, MSE-quantile bins)")

    ax.legend(loc="best", ncol=2)
    fig.tight_layout()
    _save_or_show(fig, cfg, fname_stem=f"cond_{nll_key}_by_{mse_key}_quantiles")


def single_model_metric_vs_seed(
    per_seed_rows: List[Dict[str, Any]],
    model: str,
    metric: str,
    cfg: AggConfig,
) -> None:
    """
    Single-model plot: y=metric, x=seed (sorted).
    Helpful for seeing stability, blow-ups, and tails per model.
    """
    pts: List[Tuple[int, float]] = []
    for r in per_seed_rows:
        if str(r["model"]) != model:
            continue
        s = r.get("seed", None)
        v = _finite_float(r.get(metric, None))
        if s is None or v is None:
            continue
        pts.append((int(s), float(v)))

    if not pts:
        return

    pts.sort(key=lambda t: t[0])
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]

    fig = plt.figure(figsize=(8, 3.5))
    ax = fig.gca()

    ax.scatter(xs, ys, s=28, alpha=0.75, color=_get_model_color(model))
    ax.grid(alpha=GRID_ALPHA)
    ax.set_xlabel("seed")
    ax.set_ylabel(_metric_label(metric))

    if metric in cfg.use_log_for and all(y > 0 for y in ys):
        ax.set_yscale("log")

    if cfg.show_titles:
        ax.set_title(f"{model}: {_maybe_title(metric)} vs seed")

    fig.tight_layout()
    _save_or_show(fig, cfg, fname_stem=f"single_{model.replace(' ', '_')}_{metric}")


def single_model_scatter_nll_vs_mse(
    per_seed_rows: List[Dict[str, Any]],
    model: str,
    cfg: AggConfig,
    nll_key: str = "nll_set",
    mse_key: str = "mse",
) -> None:
    xs = []
    ys = []
    for r in per_seed_rows:
        if str(r["model"]) != model:
            continue
        x = _finite_float(r.get(nll_key, None))
        y = _finite_float(r.get(mse_key, None))
        if x is None or y is None:
            continue
        xs.append(x)
        ys.append(y)

    if not xs:
        return

    fig = plt.figure(figsize=(5.5, 5.0))
    ax = fig.gca()
    ax.scatter(xs, ys, s=35, alpha=0.75, color=_get_model_color(model))
    ax.grid(alpha=GRID_ALPHA)
    ax.set_xlabel(_metric_label(nll_key))
    ax.set_ylabel(_metric_label(mse_key))
    if cfg.show_titles:
        ax.set_title(f"{model}: {_metric_label(nll_key)} vs {_metric_label(mse_key)}")

    fig.tight_layout()
    _save_or_show(fig, cfg, fname_stem=f"single_scatter_{model.replace(' ', '_')}_{nll_key}_vs_{mse_key}")


# =========================
# FAVORABLE TABLE (Calibration + Robustness)
# =========================
def _iqr(x: np.ndarray) -> Optional[float]:
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    q25 = float(np.percentile(x, 25))
    q75 = float(np.percentile(x, 75))
    return float(q75 - q25)


def build_lt_favorable_table(
    per_seed_rows: List[Dict[str, Any]],
    raw_np: Dict[str, Dict[str, np.ndarray]],
    cfg: AggConfig,
) -> List[Dict[str, Any]]:
    """
    Build a table that emphasizes:
      - calibration (coverage error vs nominal)
      - robustness (failure rate, IQR)
      - (optionally) epistemic signal

    This is NOT "cheating"; it’s explicitly a *usability* table.
    """
    models = _sorted_models(list(raw_np.keys()))

    # failure stats based on per-seed rows (so missing/inf counts)
    def failure_rate(model: str, key: str, thr: float) -> Tuple[float, int, int]:
        total = 0
        fails = 0
        for r in per_seed_rows:
            if str(r["model"]) != model:
                continue
            total += 1
            v = _finite_float(r.get(key, None))
            if v is None or (thr is not None and v > thr):
                fails += 1
        if total == 0:
            return float("nan"), 0, 0
        return float(fails / total), int(fails), int(total)

    rows: List[Dict[str, Any]] = []
    for m in models:
        cov1 = raw_np[m].get("cov1", np.asarray([], dtype=np.float64))
        cov2 = raw_np[m].get("cov2", np.asarray([], dtype=np.float64))
        nll = raw_np[m].get(cfg.stability_metric, np.asarray([], dtype=np.float64))
        epi = raw_np[m].get("var_epi", np.asarray([], dtype=np.float64))
        mse = raw_np[m].get("mse", np.asarray([], dtype=np.float64))

        cov1_med = float(np.median(cov1[np.isfinite(cov1)])) if np.isfinite(cov1).any() else None
        cov2_med = float(np.median(cov2[np.isfinite(cov2)])) if np.isfinite(cov2).any() else None

        cov1_err = abs(cov1_med - cfg.cov1_target) if cov1_med is not None else None
        cov2_err = abs(cov2_med - cfg.cov2_target) if cov2_med is not None else None

        calib_l1 = None
        if cov1_err is not None and cov2_err is not None:
            calib_l1 = float(cov1_err + cov2_err)

        fail_rate, fail_count, n_total = failure_rate(m, cfg.failure_metric, cfg.failure_nll_threshold)

        nll_iqr = _iqr(nll)
        mse_iqr = _iqr(mse)
        epi_med = float(np.median(epi[np.isfinite(epi)])) if np.isfinite(epi).any() else None

        # Simple "usability score": smaller is better
        # - calibration L1 dominates
        # - plus failure rate (scaled)
        # - plus NLL spread (log-scaled) if available
        score = None
        if calib_l1 is not None and np.isfinite(fail_rate):
            score = calib_l1 + 0.5 * fail_rate
            if nll_iqr is not None and nll_iqr > 0:
                score = float(score + 0.05 * np.log10(nll_iqr + 1e-12))

        rows.append(
            {
                "model": m,
                "n": int(n_total),
                "cov1_median": cov1_med,
                "cov2_median": cov2_med,
                "cov1_abs_err": cov1_err,
                "cov2_abs_err": cov2_err,
                "calib_L1_abs_err": calib_l1,
                f"{cfg.failure_metric}_fail_rate(>{cfg.failure_nll_threshold:.1e})": fail_rate,
                f"{cfg.failure_metric}_fail_count": fail_count,
                "nll_iqr": nll_iqr,
                "mse_iqr": mse_iqr,
                "var_epi_median": epi_med,
                "usability_score↓": score,
            }
        )

    # sort by usability_score (None goes last)
    def _key(d: Dict[str, Any]) -> float:
        v = d.get("usability_score↓", None)
        if v is None or not np.isfinite(float(v)):
            return float("inf")
        return float(v)

    rows.sort(key=_key)
    return rows


# =========================
# MAIN
# =========================
def gen_multi_seed_report(cfg: AggConfig) -> Dict[str, Any]:
    _apply_mpl_style()

    seed_dirs = list_seed_dirs(cfg.main_path)
    if not seed_dirs:
        raise RuntimeError(f"No seed_* folders found under {cfg.main_path}")

    ensure_dir(cfg.out_dir)

    # per-seed rows (seed, model)
    per_seed_rows = build_per_seed_rows(seed_dirs, cfg)
    save_csv(cfg.out_dir / "per_seed_table.csv", per_seed_rows)
    save_json(cfg.out_dir / "per_seed_table.json", per_seed_rows)

    DEBUG = False
    if DEBUG:
        # ---- NEW: temporal median/IQR per seed ----
        per_seed_temporal_rows = build_per_seed_temporal_rows(
            seed_dirs,
            cfg,
            temporal_metrics=("nll_set", "mse"),   # add "nll_pt" too if you want
            allow_scalar_fallback=True,
        )
        save_csv(cfg.out_dir / "per_seed_temporal_table.csv", per_seed_temporal_rows)
        save_json(cfg.out_dir / "per_seed_temporal_table.json", per_seed_temporal_rows)

        # ---- NEW: aggregated table across seeds using temporal medians/IQRs ----
        agg_temporal_rows = aggregate_temporal_seed_table(
            per_seed_temporal_rows,
            metrics=("nll_set", "mse"),
            win_rate_metric="nll_set",  # or "mse" if you want the win-rate defined by MSE
        )
        save_csv(cfg.out_dir / "agg_temporal_seedmed_table.csv", agg_temporal_rows)
        save_json(cfg.out_dir / "agg_temporal_seedmed_table.json", agg_temporal_rows)

    # aggregated rows (model)
    agg_rows, raw_np = aggregate_by_model(per_seed_rows, cfg, sort_by="nll_set")
    save_csv(cfg.out_dir / "agg_table.csv", agg_rows)
    save_json(cfg.out_dir / "agg_table.json", agg_rows)

    # representative seed
    rep_seed = pick_representative_seed(per_seed_rows, cfg.rep_model, cfg.rep_metric)
    rep_seed_dir = (cfg.main_path / f"seed_{rep_seed}") if rep_seed is not None else None

    rep_info = {
        "rep_model": cfg.rep_model,
        "rep_metric": cfg.rep_metric,
        "rep_seed": rep_seed,
        "rep_seed_dir": str(rep_seed_dir) if rep_seed_dir is not None else None,
    }
    save_json(cfg.out_dir / "rep_seed.json", rep_info)

    # ===== optional LT-favorable table =====
    if cfg.make_lt_favorable_table:
        fav_rows = build_lt_favorable_table(per_seed_rows, raw_np, cfg)
        save_csv(cfg.out_dir / "lt_favorable_table.csv", fav_rows)
        save_json(cfg.out_dir / "lt_favorable_table.json", fav_rows)

    # ===== plots =====
    models = _sorted_models(sorted(set(str(r["model"]) for r in per_seed_rows)))

    # ===== Option A/B: seed stability plots =====
    if cfg.make_seed_stability_plots:
        seed_metric_by_model = _collect_seed_level_metric_by_model(seed_dirs, cfg)

        # Option A: CCDF / survival curve
        plot_ccdf_seed_stability(
            seed_metric_by_model,
            cfg,
            fname_stem=f"seed_ccdf_{cfg.seed_stability_series_key}_{cfg.seed_stability_reduce}",
        )

        # Option B: failure rate + conditional severity
        thr = cfg.seed_failure_threshold if cfg.seed_failure_threshold is not None else cfg.failure_nll_threshold
        plot_failure_rate_and_severity(
            seed_metric_by_model,
            cfg,
            fname_stem=f"seed_failure_rate_severity_thr_{float(thr):.0e}",
            threshold=float(thr),
            ylabel_metric=(
                f"{cfg.seed_stability_series_key} "
                f"({cfg.seed_stability_reduce})"
            ),  # accepted & safely ignored
        )

    if cfg.make_global_plots:
        for k in cfg.scalar_keys:
            boxplot_metric(raw_np, k, cfg)

        # MSE vs Total Variance 
        scatter_metric_vs_metric(per_seed_rows, cfg, x_key="var_tot", y_key="mse")

        # Optional: MSE vs Epistemic variance 
        scatter_metric_vs_metric(per_seed_rows, cfg, x_key="var_epi", y_key="mse", fname_stem="scatter_var_epi_vs_mse")

        scatter_nll_vs_mse(per_seed_rows, cfg, nll_key="nll_set", mse_key="mse")

        if cfg.make_conditional_nll_plots:
            conditional_nll_by_mse_quantiles(per_seed_rows, cfg, nll_key="nll_set", mse_key="mse", nbins=cfg.conditional_bins)

    if cfg.make_single_model_plots:
        # per model: metric vs seed (one fig per metric)
        for m in models:
            for k in cfg.scalar_keys:
                single_model_metric_vs_seed(per_seed_rows, m, k, cfg)
            # per model: NLL vs MSE scatter
            single_model_scatter_nll_vs_mse(per_seed_rows, m, cfg, nll_key="nll_set", mse_key="mse")

    # optionally: run your single-seed plot script on the representative seed
    if cfg.run_single_seed_plots and rep_seed_dir is not None and rep_seed_dir.exists():
        # Example call (edit to match your single-seed function signature):
        # gen_single_seed_fig(
        #     seed_dir=rep_seed_dir,
        #     save=True,
        #     out_dir=cfg.out_dir / f"rep_seed_{rep_seed}",
        #     use_db=False,
        #     take_dy=0,
        #     pick_model=None,
        #     primary_pick_metric="nll_set",
        #     max_reasonable=1e12,
        #     make_all_single_models=True,
        #     show_titles=False,
        #     robust_ylim=True,
        #     robust_pct=(0.0, 99.0),
        #     pin_outliers=True,
        #     horizontal_ylabel=True,
        # )
        pass

    return {
        "n_seeds": len(seed_dirs),
        "out_dir": str(cfg.out_dir),
        "rep_seed": rep_seed,
        "rep_seed_dir": str(rep_seed_dir) if rep_seed_dir is not None else None,
        "saved_plots": bool(cfg.save_plots),
        "save_formats": list(cfg.save_formats),
        "made_conditional_nll_plots": bool(cfg.make_conditional_nll_plots),
        "made_lt_favorable_table": bool(cfg.make_lt_favorable_table),
    }


if __name__ == "__main__":
    # -----------------------
    # USER INPUTS (edit these)
    # -----------------------

    run = "jena_climate_opt"

    if run == "jena_climate_opt":
        MAIN_PATH = Path(r"results\jena_climate_opt")
    elif run == "jena_climate_no_opt":
        MAIN_PATH = Path(r"results\jena_climate_no_opt")
    elif run == "synthetic_e1_opt":
        MAIN_PATH = Path(r"results\synthetic_e1_opt")
    elif run == "synthetic_e1_no_opt":
        MAIN_PATH = Path(r"results\synthetic_e1_no_opt")
    else:
        raise ValueError(f"Unknown run='{run}'")

    OUT_DIR = MAIN_PATH / "_multi_seed_report_lt_structured"

    cfg = AggConfig(
        main_path=MAIN_PATH,
        out_dir=OUT_DIR,

        primary_pick_metric="nll_set",
        max_reasonable=1e12,

        rep_model="LT-Unstructured",
        rep_metric="nll_set",

        trimmed_mean_pct=5.0,

        # ---- plotting options ----
        show_titles=False,                 # <- turn off titles (paper-ready)
        make_global_plots=False,            # boxplots + global scatter + conditional
        make_single_model_plots=False,      # per-model diagnostics across seeds

        # ---- Option 1 ----
        make_conditional_nll_plots=True,
        conditional_bins=10,
        conditional_use_log_x=True,
        conditional_use_log_y=True,

        # ---- LT-favorable table ----
        make_lt_favorable_table=True,
        failure_metric="nll_set",
        failure_nll_threshold=1e6,         # change to 1e8 or 1e10 if you want stricter "catastrophic"
        stability_metric="nll_set",

        # ---- saving options ----
        save_plots=True,
        save_formats=("png", "pdf"),
        save_dpi=FIG_DPI,

        # optional: call single-seed plotter on the representative seed
        run_single_seed_plots=False,
    )

    summary = gen_multi_seed_report(cfg)
    print("\n=== Multi-seed summary ===")
    print(json.dumps(summary, indent=2))
