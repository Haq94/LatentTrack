# utils/gen_single_seed_figs.py
from __future__ import annotations

import json
import re
import argparse
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt

from utils.metrics_loader import MetricsLoader, RunRecord


# =========================
# GLOBAL STYLE KNOBS
# =========================
FIG_DPI = 150
TITLE_FONTSIZE = 12
LABEL_FONTSIZE = 10
TICK_FONTSIZE = 9
LEGEND_FONTSIZE = 9
LINEWIDTH = 1.8
GRID_ALPHA = 0.25
SCATTER_S = 8
SCATTER_ALPHA = 0.35

DEFAULT_FIGSIZE_WIDE = (10, 3)
DEFAULT_FIGSIZE_SINGLE = (10, 3)
DEFAULT_FIGSIZE_HEAT = (10, 4)
DEFAULT_FIGSIZE_SCAT = (6, 5)
DEFAULT_FIGSIZE_SCAT_OVERLAY = (7, 6)

DB_EPS = 1e-12

# Robust ylim defaults (percentiles)
ROBUST_PCT_DEFAULT = (1.0, 99.0)
OUTLIER_MARKER_S = 18
OUTLIER_ALPHA = 0.85


# =========================
# MODEL COLORS (stable)
# =========================
MODEL_COLORS: Dict[str, str] = {
    # LatentTrack variants
    "LT-Structured": "#1f77b4",
    "LT-Structured+": "#1f77b4",
    "LT-Structured (AMP)": "#1f77b4",
    "LT-Unstructured": "#2ca02c",
    "LT": "#1f77b4",
    # Stateful baselines
    "VRNN": "#d62728",
    "DSSM": "#ff7f0e",
    # Static baselines
    "MC-DO": "#9467bd",
    "DeepEns": "#8c564b",
    "BBB": "#e377c2",
    # Deterministic / misc
    "DetMLP": "#7f7f7f",
    "MLP": "#7f7f7f",
}

MODEL_ALIASES: Dict[str, str] = {
    "LatentTrack-Structured": "LT-Structured",
    "LatentTrack Structured": "LT-Structured",
    "LT_structured": "LT-Structured",
    "LT_unstructured": "LT-Unstructured",
    "LatentTrack": "LT",
    "MC Dropout": "MC-DO",
    "Deep Ensemble": "DeepEns",
    "Bayes-by-Backprop": "BBB",
}


# =========================
# LABELS (mathtext / latex-ish)
# =========================
AXIS_LABELS = {
    "t": r"$t$",
    "x": r"$x_t$",
    "y": r"$y_t$",
    "mean": r"$\mathbb{E}[y_t \mid \cdot]$",
    "Nt": r"$N_t$",
}

# Paper-ready ylabels for common series keys
METRIC_YLABELS: Dict[str, str] = {
    "series__mse_pt": r"$\mathrm{MSE}$",
    "series__nll_pt": r"$\mathrm{NLL}_{\mathrm{point}}$",
    "series__nll_set": r"$\mathrm{NLL}_{\mathrm{set}}$",
    "series__var_tot": r"$\sigma_{\mathrm{Total}}^2$",
    "series__var_epi": r"$\sigma_{\mathrm{Epistemic}}^2$",
    "series__var_ale": r"$\sigma_{\mathrm{Aleatoric}}^2$",
    "series__cov1": r"$\mathrm{Coverage}_{1\sigma}$",
    "series__cov2": r"$\mathrm{Coverage}_{2\sigma}$",
}


# =========================
# UTIL
# =========================
def _apply_mpl_style() -> None:
    plt.rcParams.update(
        {
            "figure.dpi": FIG_DPI,
            "axes.titlesize": TITLE_FONTSIZE,
            "axes.labelsize": LABEL_FONTSIZE,
            "xtick.labelsize": TICK_FONTSIZE,
            "ytick.labelsize": TICK_FONTSIZE,
            "legend.fontsize": LEGEND_FONTSIZE,
            "lines.linewidth": LINEWIDTH,
            "axes.labelpad": 8,
        }
    )


def to_db(x: Any, eps: float = DB_EPS) -> Any:
    """10*log10(x) for power-like quantities (MSE, variance)."""
    if x is None:
        return None
    x = np.asarray(x)
    return 10.0 * np.log10(np.maximum(x, eps))


def ensure_dir(p: Path) -> Path:
    p.mkdir(parents=True, exist_ok=True)
    return p


def _safe_name(s: str) -> str:
    s = str(s)
    s = re.sub(r"[^\w\-.]+", "_", s)
    return s.strip("_")


def savefig_maybe(save: bool, out_dir: Optional[Path], name: str) -> None:
    if not save:
        return
    if out_dir is None:
        raise ValueError("save=True but out_dir=None")
    ensure_dir(out_dir)

    stem = out_dir / _safe_name(name)

    # PNG
    plt.savefig(stem.with_suffix(".png"), bbox_inches="tight")

    # PDF
    plt.savefig(stem.with_suffix(".pdf"), bbox_inches="tight")



def fmt_scalar(v: Any) -> str:
    if v is None:
        return "None"
    if isinstance(v, (np.floating, float, np.integer, int)):
        return f"{float(v):.6g}"
    return str(v)


def model_name_from_run(r: RunRecord) -> str:
    m = r.meta or {}
    name = str(m.get("model_name", r.run_dir.name))
    return MODEL_ALIASES.get(name, name)


def seed_from_run(r: RunRecord) -> Any:
    m = r.meta or {}
    if "seed" in m:
        return m["seed"]
    for part in r.run_dir.parts:
        if part.startswith("seed_"):
            try:
                return int(part.split("_", 1)[1])
            except Exception:
                return part
    return None


def _finite_float(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except Exception:
        return None
    if not np.isfinite(v):
        return None
    return v


def _get_model_color(model: str) -> str:
    model = MODEL_ALIASES.get(model, model)
    if model in MODEL_COLORS:
        return MODEL_COLORS[model]
    cmap = plt.get_cmap("tab20")
    idx = (abs(hash(model)) % 20)
    return cmap(idx)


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


def _get_Nt_from_test(test: Dict[str, Any]) -> Optional[int]:
    for k in ("series__y", "series__mean", "series__mse_pt", "series__var_tot"):
        arr = test.get(k, None)
        if arr is None:
            continue
        A = np.asarray(arr)
        if A.ndim == 3:
            return int(A.shape[1])
        if A.ndim == 2:
            return int(A.shape[1])
        if A.ndim == 1:
            return 1
    return None



def _select_dy(arr: np.ndarray, take_dy: int) -> np.ndarray:
    """
    Accepts:
      (T,)             -> return as-is
      (T, N_t)         -> return as-is
      (T, N_t, D_y)    -> select D_y
    """
    if arr.ndim == 1:
        return arr
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3:
        return arr[:, :, take_dy]
    raise ValueError(f"Expected 1D, 2D, or 3D (T[,N_t[,D_y]]), got {arr.shape}")



def reduce_over_Nt(arr: Any, take_dy: int = 0, mode: str = "mean") -> Optional[np.ndarray]:
    """
    Reduce arrays to shape (T,):
      (T,)             -> return as-is
      (T, N_t)         -> reduce over N_t
      (T, N_t, D_y)    -> select D_y, reduce over N_t
    """
    if arr is None:
        return None

    A = np.asarray(arr)

    # Already reduced
    if A.ndim == 1:
        return A

    A2 = _select_dy(A, take_dy=take_dy)

    if A2.ndim == 1:
        return A2

    if A2.ndim == 2:
        if mode == "mean":
            return A2.mean(axis=1)
        if mode == "sum":
            return A2.sum(axis=1)

    raise ValueError(f"Cannot reduce array with shape {A.shape}")



def _metric_ylabel(metric_key: str) -> str:
    return METRIC_YLABELS.get(
        metric_key,
        r"$" + metric_key.replace("series__", "").replace("_", r"\_") + r"$",
    )


def _set_ylabel_pretty(label: str, horizontal: bool = True) -> None:
    ax = plt.gca()
    if horizontal:
        ax.set_ylabel(label, rotation=0, ha="right", va="center")
    else:
        ax.set_ylabel(label)


def _ylabel_over_Nt(Nt: Optional[int], base: str, reduce_mode: str, apply_db: bool) -> str:
    """
    Build a sane y-label, avoiding "sum over N_t" for mean, etc.
    """
    db = r"\ (\mathrm{dB})" if apply_db else ""
    if Nt is None or Nt == 1:
        return base + db
    if reduce_mode == "mean":
        return base + r"\ \mathrm{avg\ over}\ " + AXIS_LABELS["Nt"] + db
    else:
        return base + r"\ \mathrm{sum\ over}\ " + AXIS_LABELS["Nt"] + db


def robust_ylim_from_series(
    series_list: List[np.ndarray],
    pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
) -> Optional[Tuple[float, float]]:
    vals = []
    for s in series_list:
        if s is None:
            continue
        s = np.asarray(s).reshape(-1)
        s = s[np.isfinite(s)]
        if s.size:
            vals.append(s)
    if not vals:
        return None
    allv = np.concatenate(vals, axis=0)
    lo, hi = np.percentile(allv, [pct[0], pct[1]])
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        return None
    return float(lo), float(hi)


def annotate_outliers_pinned(
    t: np.ndarray,
    y: np.ndarray,
    lo: float,
    hi: float,
    color: str,
) -> None:
    """Pin outliers to the plot bounds and mark them."""
    y = np.asarray(y)
    t = np.asarray(t)

    hi_mask = np.isfinite(y) & (y > hi)
    lo_mask = np.isfinite(y) & (y < lo)

    if np.any(hi_mask):
        plt.scatter(
            t[hi_mask],
            np.full(int(np.sum(hi_mask)), hi),
            s=OUTLIER_MARKER_S,
            alpha=OUTLIER_ALPHA,
            color=color,
            marker="^",
            linewidths=0.0,
            zorder=4,
        )

    if np.any(lo_mask):
        plt.scatter(
            t[lo_mask],
            np.full(int(np.sum(lo_mask)), lo),
            s=OUTLIER_MARKER_S,
            alpha=OUTLIER_ALPHA,
            color=color,
            marker="v",
            linewidths=0.0,
            zorder=4,
        )


def _plot_truth_line_if_available(
    t: np.ndarray,
    y: Any,
    take_dy: int,
    label: str = "truth",
    color: str = "k",
) -> None:
    if y is None:
        return
    Y = np.asarray(y)
    if Y.ndim == 3:
        Y2 = Y[:, :, take_dy]
    elif Y.ndim == 2:
        Y2 = Y
    else:
        return
    Nt = Y2.shape[1]
    if Nt != 1:
        return
    y_line = Y2[:, 0]
    plt.plot(t, y_line, color=color, linestyle="--", linewidth=1.6, label=label)


# =========================
# LOAD
# =========================
def load_seed_runs(seed_dir: str | Path) -> List[RunRecord]:
    seed_dir = Path(seed_dir)
    if not seed_dir.exists():
        raise FileNotFoundError(f"seed_dir not found: {seed_dir}")
    return MetricsLoader(results_root=seed_dir).load_all()


def pick_best_by_model(
    runs: List[RunRecord],
    primary: str = "nll_set",
    secondary: str = "nll_pt",
    fallback: str = "mse",
    max_reasonable: Optional[float] = 1e6,
) -> Dict[str, RunRecord]:
    """
    Robust best-run selection per model:
    - prefers primary -> secondary -> fallback
    - ignores NaN/inf and (optionally) ignores values > max_reasonable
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
# TABLES
# =========================
def make_scalar_table(
    runs: List[RunRecord],
    scalar_keys: Optional[List[str]] = None,
    sort_by: Optional[str] = "nll_set",
    ascending: bool = True,
) -> Tuple[List[Dict[str, Any]], str]:
    if scalar_keys is None:
        scalar_keys = ["mse", "nll_pt", "nll_set", "cov1", "cov2", "var_ale", "var_epi", "var_tot"]

    rows: List[Dict[str, Any]] = []
    for r in runs:
        rows.append(
            {
                "model": model_name_from_run(r),
                "seed": seed_from_run(r),
                **{k: r.test.get(k) for k in scalar_keys},
                "path": str(r.run_dir),
            }
        )

    if sort_by is None:
        rows.sort(key=lambda d: (str(d["model"]), str(d["seed"])))
    else:

        def _key(d: Dict[str, Any]) -> float:
            v = _finite_float(d.get(sort_by, None))
            return v if v is not None else float("inf")

        rows.sort(key=_key, reverse=not ascending)

    header = ["rank", "model", "seed"] + scalar_keys
    for i, d in enumerate(rows, start=1):
        d["rank"] = i

    colw = {h: max(len(h), 10) for h in header}
    for d in rows:
        colw["model"] = max(colw["model"], len(str(d["model"])))
        colw["seed"] = max(colw["seed"], len(str(d["seed"])))
        colw["rank"] = max(colw["rank"], len(str(d["rank"])))

    lines = []
    lines.append(" | ".join([h.ljust(colw[h]) for h in header]))
    lines.append("-" * (sum(colw[h] for h in header) + 3 * (len(header) - 1)))
    for d in rows:
        line = []
        for h in header:
            line.append(fmt_scalar(d.get(h)).ljust(colw[h]))
        lines.append(" | ".join(line))

    return rows, "\n".join(lines)


def save_scalar_table(rows: List[Dict[str, Any]], out_dir: Path, name: str = "scalar_table") -> None:
    ensure_dir(out_dir)
    import csv

    csv_path = out_dir / f"{_safe_name(name)}.csv"
    keys = list(rows[0].keys()) if rows else []
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)

    (out_dir / f"{_safe_name(name)}.json").write_text(json.dumps(rows, indent=2))


# =========================
# PLOTTING HELPERS
# =========================
def _maybe_title(s: str, show_titles: bool) -> str:
    return s if show_titles else ""


# =========================
# PLOTS
# =========================
def overlay_metric_vs_t(
    best_by_model: Dict[str, RunRecord],
    metric_key: str,
    title: str,
    take_dy: int = 0,
    apply_db: bool = False,
    reduce_mode: str = "mean",
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: Optional[str] = None,
    # NEW:
    robust_ylim: bool = False,
    robust_pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
    pin_outliers: bool = True,
    horizontal_ylabel: bool = True,
) -> None:
    """
    Generic overlay for metrics that ARE meaningful to reduce over N_t (MSE/var/NLL/coverage).
    """
    plt.figure(figsize=DEFAULT_FIGSIZE_WIDE)
    any_plotted = False

    models = _sorted_models(list(best_by_model.keys()))
    Nt_any: Optional[int] = None

    plotted: List[Tuple[np.ndarray, np.ndarray, str]] = []
    series_for_ylim: List[np.ndarray] = []

    for model in models:
        r = best_by_model[model]
        test = r.test
        t = test.get("series__t", None)
        arr = test.get(metric_key, None)
        if t is None or arr is None:
            continue

        t = np.asarray(t)
        Nt_any = Nt_any or _get_Nt_from_test(test)

        s = reduce_over_Nt(arr, take_dy=take_dy, mode=reduce_mode)
        if s is None:
            continue
        if apply_db:
            s = to_db(s)

        c = _get_model_color(model)
        plt.plot(t, s, label=model, color=c)
        plotted.append((t, s, c))
        series_for_ylim.append(s)
        any_plotted = True

    if not any_plotted:
        plt.close()
        print(f"[skip overlay] {title}: nothing to plot")
        return

    if robust_ylim:
        lim = robust_ylim_from_series(series_for_ylim, pct=robust_pct)
        if lim is not None:
            lo, hi = lim
            plt.ylim(lo, hi)
            if pin_outliers:
                for (tt, ss, cc) in plotted:
                    annotate_outliers_pinned(tt, ss, lo, hi, color=cc)

    if show_titles:
        plt.title(_maybe_title(title + (" (dB)" if apply_db else ""), show_titles))

    plt.xlabel(AXIS_LABELS["t"])
    ylab_base = _metric_ylabel(metric_key)
    ylab = _ylabel_over_Nt(Nt_any, base=ylab_base, reduce_mode=reduce_mode, apply_db=apply_db)
    _set_ylabel_pretty(ylab, horizontal=horizontal_ylabel)

    plt.grid(alpha=GRID_ALPHA)
    plt.legend(loc="best")
    plt.tight_layout()

    if fname is None:
        fname = metric_key.replace("series__", "overlay__")
    savefig_maybe(save, out_dir, fname)
    plt.show()


def heatmap_TNt(
    arr: Any,
    title: str,
    take_dy: int = 0,
    apply_db: bool = False,
    show_titles: bool = True,
    xlabel: str = "",
    ylabel: str = "",
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: Optional[str] = None,
) -> None:
    if arr is None:
        print(f"[skip] {title}")
        return

    A = np.asarray(arr)
    A2 = _select_dy(A, take_dy=take_dy)  # (T,Nt)
    if apply_db:
        A2 = to_db(A2)

    plt.figure(figsize=DEFAULT_FIGSIZE_HEAT)
    plt.imshow(A2, aspect="auto", origin="lower")
    plt.colorbar()

    if show_titles:
        plt.title(_maybe_title(title + (" (dB)" if apply_db else ""), show_titles))

    plt.xlabel(xlabel if xlabel else AXIS_LABELS["Nt"])
    plt.ylabel(ylabel if ylabel else AXIS_LABELS["t"])
    plt.tight_layout()
    if fname is not None:
        savefig_maybe(save, out_dir, fname)
    plt.show()


def overlay_mean_with_truth_if_Nt1(
    best_by_model: Dict[str, RunRecord],
    seed_name: str,
    take_dy: int = 0,
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: str = "overlay__mean_and_truth",
    # NEW:
    robust_ylim: bool = False,
    robust_pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
    pin_outliers: bool = True,
    horizontal_ylabel: bool = True,
) -> None:
    """
    If N_t == 1: plot truth and each model mean vs t.
    If N_t > 1: do NOT plot a line (not meaningful). Use per-model heatmaps instead.
    """
    Nt: Optional[int] = None
    truth_t: Optional[np.ndarray] = None
    truth_y: Any = None

    for _, r in best_by_model.items():
        Nt = Nt or _get_Nt_from_test(r.test)
        if truth_t is None and r.test.get("series__t", None) is not None:
            truth_t = np.asarray(r.test["series__t"])
        if truth_y is None and r.test.get("series__y", None) is not None:
            truth_y = r.test["series__y"]

    if Nt is None:
        print("[skip mean] could not infer N_t")
        return
    if Nt != 1:
        print(f"[skip mean overlay] N_t={Nt} (use heatmaps)")
        return

    plt.figure(figsize=DEFAULT_FIGSIZE_WIDE)

    # truth first
    if truth_t is not None:
        _plot_truth_line_if_available(truth_t, truth_y, take_dy=take_dy, label="truth", color="k")

    models = _sorted_models(list(best_by_model.keys()))
    any_plotted = False
    plotted: List[Tuple[np.ndarray, np.ndarray, str]] = []
    series_for_ylim: List[np.ndarray] = []

    for model in models:
        r = best_by_model[model]
        test = r.test
        t = test.get("series__t", None)
        mean = test.get("series__mean", None)
        if t is None or mean is None:
            continue

        t = np.asarray(t)
        M = np.asarray(mean)
        M2 = _select_dy(M, take_dy=take_dy)  # (T,Nt)
        if M2.shape[1] != 1:
            continue

        y = M2[:, 0]
        c = _get_model_color(model)
        plt.plot(t, y, label=model, color=c)
        plotted.append((t, y, c))
        series_for_ylim.append(y)
        any_plotted = True

    if not any_plotted:
        plt.close()
        print("[skip mean overlay] nothing to plot")
        return

    if robust_ylim:
        lim = robust_ylim_from_series(series_for_ylim, pct=robust_pct)
        if lim is not None:
            lo, hi = lim
            plt.ylim(lo, hi)
            if pin_outliers:
                for (tt, yy, cc) in plotted:
                    annotate_outliers_pinned(tt, yy, lo, hi, color=cc)

    if show_titles:
        plt.title(_maybe_title(f"{seed_name}: mean vs t (with truth)", show_titles))
    plt.xlabel(AXIS_LABELS["t"])
    _set_ylabel_pretty(AXIS_LABELS["mean"], horizontal=horizontal_ylabel)
    plt.grid(alpha=GRID_ALPHA)
    plt.legend(loc="best")
    plt.tight_layout()
    savefig_maybe(save, out_dir, fname)
    plt.show()


def per_model_mean_truth_heatmaps_if_Ntgt1(
    best_by_model: Dict[str, RunRecord],
    seed_name: str,
    take_dy: int = 0,
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
) -> None:
    """
    If N_t > 1: for each model, create heatmaps for mean and truth.
    Also create a single truth heatmap (first available).
    """
    Nt: Optional[int] = None
    for _, r in best_by_model.items():
        Nt = Nt or _get_Nt_from_test(r.test)
    if Nt is None or Nt <= 1:
        return

    # truth heatmap (once)
    truth_done = False
    for _, r in best_by_model.items():
        y = r.test.get("series__y", None)
        if y is not None:
            heatmap_TNt(
                y,
                title=f"{seed_name}: truth y (T×N_t)",
                take_dy=take_dy,
                apply_db=False,
                show_titles=show_titles,
                xlabel=AXIS_LABELS["Nt"],
                ylabel=AXIS_LABELS["t"],
                save=save,
                out_dir=out_dir,
                fname="truth__heat__y",
            )
            truth_done = True
            break
    if not truth_done:
        print("[warn] no series__y found for truth heatmap")

    # per-model mean heatmaps
    for model in _sorted_models(list(best_by_model.keys())):
        r = best_by_model[model]
        mean = r.test.get("series__mean", None)
        if mean is None:
            continue
        heatmap_TNt(
            mean,
            title=f"{seed_name}: {model} mean (T×N_t)",
            take_dy=take_dy,
            apply_db=False,
            show_titles=show_titles,
            xlabel=AXIS_LABELS["Nt"],
            ylabel=AXIS_LABELS["t"],
            save=save,
            out_dir=out_dir,
            fname=f"{model}__heat__mean",
        )


def single_model_metric_vs_t(
    r: RunRecord,
    metric_key: str,
    title: str,
    take_dy: int = 0,
    apply_db: bool = False,
    reduce_mode: str = "mean",
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: Optional[str] = None,
    # NEW:
    robust_ylim: bool = False,
    robust_pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
    pin_outliers: bool = True,
    horizontal_ylabel: bool = True,
) -> None:
    model = model_name_from_run(r)
    test = r.test
    t = test.get("series__t", None)
    arr = test.get(metric_key, None)
    if t is None or arr is None:
        print(f"[skip single] {model}: missing {metric_key}")
        return

    t = np.asarray(t)
    Nt = _get_Nt_from_test(test)

    s = reduce_over_Nt(arr, take_dy=take_dy, mode=reduce_mode)
    if s is None:
        print(f"[skip single] {model}: could not reduce {metric_key}")
        return
    if apply_db:
        s = to_db(s)

    plt.figure(figsize=DEFAULT_FIGSIZE_SINGLE)
    c = _get_model_color(model)
    plt.plot(t, s, color=c)

    if robust_ylim:
        lim = robust_ylim_from_series([s], pct=robust_pct)
        if lim is not None:
            lo, hi = lim
            plt.ylim(lo, hi)
            if pin_outliers:
                annotate_outliers_pinned(t, s, lo, hi, color=c)

    if show_titles:
        plt.title(_maybe_title(title + (" (dB)" if apply_db else ""), show_titles))

    plt.xlabel(AXIS_LABELS["t"])
    ylab_base = _metric_ylabel(metric_key)
    ylab = _ylabel_over_Nt(Nt, base=ylab_base, reduce_mode=reduce_mode, apply_db=apply_db)
    _set_ylabel_pretty(ylab, horizontal=horizontal_ylabel)
    plt.grid(alpha=GRID_ALPHA)
    plt.tight_layout()

    if fname is None:
        fname = f"{model}__single__{metric_key.replace('series__','')}"
    savefig_maybe(save, out_dir, fname)
    plt.show()


def _flatten_mse_var(
    mse_pt_T: Any,
    var_tot_T: Any,
    take_dy: int = 0,
    apply_db: bool = False,
) -> Optional[Tuple[np.ndarray, np.ndarray]]:
    if mse_pt_T is None or var_tot_T is None:
        return None

    mse_flat = np.asarray(mse_pt_T).reshape(-1)

    V = np.asarray(var_tot_T)
    V2 = _select_dy(V, take_dy=take_dy)  # (T,Nt)
    var_flat = np.asarray(V2).reshape(-1)

    mask = np.isfinite(mse_flat) & np.isfinite(var_flat)
    mse_flat = mse_flat[mask]
    var_flat = var_flat[mask]

    if apply_db:
        mse_flat = to_db(mse_flat)
        var_flat = to_db(var_flat)

    return mse_flat, var_flat


def scatter_mse_vs_var(
    mse_pt_T: Any,
    var_tot_T: Any,
    take_dy: int = 0,
    apply_db: bool = False,
    title: str = "MSE vs Variance",
    color: Optional[str] = None,
    label: Optional[str] = None,
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: Optional[str] = None,
    horizontal_ylabel: bool = True,
) -> None:
    flat = _flatten_mse_var(mse_pt_T, var_tot_T, take_dy=take_dy, apply_db=apply_db)
    if flat is None:
        print(f"[skip] {title}")
        return
    mse_flat, var_flat = flat

    plt.figure(figsize=DEFAULT_FIGSIZE_SCAT)
    plt.scatter(var_flat, mse_flat, s=SCATTER_S, alpha=SCATTER_ALPHA, color=color, label=label)

    if show_titles:
        plt.title(_maybe_title(title + (" (dB)" if apply_db else ""), show_titles))

    xlab = METRIC_YLABELS["series__var_tot"] + (r"\ (\mathrm{dB})" if apply_db else "")
    ylab = METRIC_YLABELS["series__mse_pt"] + (r"\ (\mathrm{dB})" if apply_db else "")

    plt.xlabel(xlab)
    _set_ylabel_pretty(ylab, horizontal=horizontal_ylabel)
    plt.grid(alpha=GRID_ALPHA)
    if label is not None:
        plt.legend(loc="best")
    plt.tight_layout()
    if fname is not None:
        savefig_maybe(save, out_dir, fname)
    plt.show()


def overlay_scatter_mse_vs_var(
    best_by_model: Dict[str, RunRecord],
    title: str,
    take_dy: int = 0,
    apply_db: bool = False,
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: str = "overlay__scatter__mse_vs_var",
    max_points_per_model: int = 25000,
    horizontal_ylabel: bool = True,
) -> None:
    plt.figure(figsize=DEFAULT_FIGSIZE_SCAT_OVERLAY)

    models = _sorted_models(list(best_by_model.keys()))
    any_plotted = False

    for model in models:
        r = best_by_model[model]
        test = r.test
        mse_pt = test.get("series__mse_pt")
        var_tot = test.get("series__var_tot")

        flat = _flatten_mse_var(mse_pt, var_tot, take_dy=take_dy, apply_db=apply_db)
        if flat is None:
            continue
        mse_flat, var_flat = flat
        if mse_flat.size == 0:
            continue

        if mse_flat.size > max_points_per_model:
            idx = np.linspace(0, mse_flat.size - 1, max_points_per_model).astype(int)
            mse_flat = mse_flat[idx]
            var_flat = var_flat[idx]

        plt.scatter(
            var_flat,
            mse_flat,
            s=SCATTER_S,
            alpha=SCATTER_ALPHA,
            color=_get_model_color(model),
            label=model,
        )
        any_plotted = True

    if not any_plotted:
        plt.close()
        print(f"[skip overlay scatter] {title}: nothing to plot")
        return

    if show_titles:
        plt.title(_maybe_title(title + (" (dB)" if apply_db else ""), show_titles))

    xlab = METRIC_YLABELS["series__var_tot"] + (r"\ (\mathrm{dB})" if apply_db else "")
    ylab = METRIC_YLABELS["series__mse_pt"] + (r"\ (\mathrm{dB})" if apply_db else "")
    plt.xlabel(xlab)
    _set_ylabel_pretty(ylab, horizontal=horizontal_ylabel)
    plt.grid(alpha=GRID_ALPHA)
    plt.legend(loc="best", markerscale=2)
    plt.tight_layout()
    savefig_maybe(save, out_dir, fname)
    plt.show()


def plot_scalar_bars(
    rows: List[Dict[str, Any]],
    key: str,
    title: str,
    sort: bool = True,
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: Optional[str] = None,
    # NEW:
    horizontal_ylabel: bool = True,
) -> None:
    xs: List[str] = []
    ys: List[float] = []

    for r in rows:
        v = _finite_float(r.get(key, None))
        if v is None:
            continue
        xs.append(str(r["model"]))
        ys.append(float(v))

    if len(xs) == 0:
        print(f"[skip bars] {key}: no finite values")
        return

    if sort:
        order = np.argsort(np.array(ys))
        xs = [xs[i] for i in order]
        ys = [ys[i] for i in order]

    colors = [_get_model_color(m) for m in xs]

    plt.figure(figsize=(10, 4))
    plt.bar(xs, ys, color=colors)

    if show_titles:
        plt.title(_maybe_title(title, show_titles))

    ylabel = {
        "mse": r"$\mathrm{MSE}$",
        "nll_pt": r"$\mathrm{NLL}_{\mathrm{point}}$",
        "nll_set": r"$\mathrm{NLL}_{\mathrm{set}}$",
        "cov1": r"$\mathrm{Coverage}_{1\sigma}$",
        "cov2": r"$\mathrm{Coverage}_{2\sigma}$",
        "var_tot": r"$\sigma_{\mathrm{Total}}^2$",
        "var_epi": r"$\sigma_{\mathrm{Epistemic}}^2$",
        "var_ale": r"$\sigma_{\mathrm{Aleatoric}}^2$",
    }.get(key, r"$" + key.replace("_", r"\_") + r"$")
    _set_ylabel_pretty(ylabel, horizontal=horizontal_ylabel)

    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=GRID_ALPHA)
    plt.tight_layout()

    if fname is None:
        fname = f"bars__{key}"
    savefig_maybe(save, out_dir, fname)
    plt.show()


def single_model_package(
    best_by_model: Dict[str, RunRecord],
    seed_name: str,
    use_db: bool,
    take_dy: int,
    show_titles: bool,
    save: bool,
    out_dir: Optional[Path],
    # NEW:
    robust_ylim: bool = False,
    robust_pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
    pin_outliers: bool = True,
    horizontal_ylabel: bool = True,
) -> None:
    """
    For each model:
      - if Nt==1: mean vs t with truth
      - else: mean heatmap
      - plus scalar-ish plots (mse/var/nll) as reduced-over-Nt lines
      - plus scatter MSE vs Var
    """
    Nt: Optional[int] = None
    for _, r in best_by_model.items():
        Nt = Nt or _get_Nt_from_test(r.test)

    truth_y = None
    for _, r in best_by_model.items():
        if truth_y is None and r.test.get("series__y", None) is not None:
            truth_y = r.test["series__y"]

    for model in _sorted_models(list(best_by_model.keys())):
        r = best_by_model[model]
        test = r.test

        # mean visualization rule
        if Nt == 1:
            t = test.get("series__t", None)
            mean = test.get("series__mean", None)
            if t is not None and mean is not None:
                t = np.asarray(t)
                M2 = _select_dy(np.asarray(mean), take_dy=take_dy)
                if M2.shape[1] == 1:
                    y = M2[:, 0]
                    c = _get_model_color(model)
                    plt.figure(figsize=DEFAULT_FIGSIZE_SINGLE)
                    _plot_truth_line_if_available(t, truth_y, take_dy=take_dy, label="truth", color="k")
                    plt.plot(t, y, color=c, label=model)

                    if robust_ylim:
                        lim = robust_ylim_from_series([y], pct=robust_pct)
                        if lim is not None:
                            lo, hi = lim
                            plt.ylim(lo, hi)
                            if pin_outliers:
                                annotate_outliers_pinned(t, y, lo, hi, color=c)

                    if show_titles:
                        plt.title(_maybe_title(f"{seed_name}: {model} mean vs t (truth)", show_titles))
                    plt.xlabel(AXIS_LABELS["t"])
                    _set_ylabel_pretty(AXIS_LABELS["mean"], horizontal=horizontal_ylabel)
                    plt.grid(alpha=GRID_ALPHA)
                    plt.legend(loc="best")
                    plt.tight_layout()
                    savefig_maybe(save, out_dir, f"{model}__single__mean_truth")
                    plt.show()
        elif Nt is not None and Nt > 1:
            mean = test.get("series__mean", None)
            if mean is not None:
                heatmap_TNt(
                    mean,
                    title=f"{seed_name}: {model} mean (T×N_t)",
                    take_dy=take_dy,
                    apply_db=False,
                    show_titles=show_titles,
                    xlabel=AXIS_LABELS["Nt"],
                    ylabel=AXIS_LABELS["t"],
                    save=save,
                    out_dir=out_dir,
                    fname=f"{model}__heat__mean",
                )

        # single lines for other metrics
        single_model_metric_vs_t(
            r,
            "series__mse_pt",
            title=f"{seed_name}: {model} MSE vs t",
            take_dy=take_dy,
            apply_db=use_db,
            reduce_mode="mean",
            show_titles=show_titles,
            save=save,
            out_dir=out_dir,
            fname=f"{model}__single__mse_pt",
            robust_ylim=robust_ylim,
            robust_pct=robust_pct,
            pin_outliers=pin_outliers,
            horizontal_ylabel=horizontal_ylabel,
        )
        single_model_metric_vs_t(
            r,
            "series__var_tot",
            title=f"{seed_name}: {model} Var_total vs t",
            take_dy=take_dy,
            apply_db=use_db,
            reduce_mode="mean",
            show_titles=show_titles,
            save=save,
            out_dir=out_dir,
            fname=f"{model}__single__var_tot",
            robust_ylim=robust_ylim,
            robust_pct=robust_pct,
            pin_outliers=pin_outliers,
            horizontal_ylabel=horizontal_ylabel,
        )
        single_model_metric_vs_t(
            r,
            "series__nll_pt",
            title=f"{seed_name}: {model} NLL_point vs t",
            take_dy=take_dy,
            apply_db=False,
            reduce_mode="mean",
            show_titles=show_titles,
            save=save,
            out_dir=out_dir,
            fname=f"{model}__single__nll_pt",
            robust_ylim=robust_ylim,
            robust_pct=robust_pct,
            pin_outliers=pin_outliers,
            horizontal_ylabel=horizontal_ylabel,
        )

        # coverage series (if present)
        if test.get("series__cov1", None) is not None:
            single_model_metric_vs_t(
                r,
                "series__cov1",
                title=f"{seed_name}: {model} Coverage 1σ vs t",
                take_dy=take_dy,
                apply_db=False,
                reduce_mode="mean",
                show_titles=show_titles,
                save=save,
                out_dir=out_dir,
                fname=f"{model}__single__cov1",
                robust_ylim=robust_ylim,
                robust_pct=robust_pct,
                pin_outliers=pin_outliers,
                horizontal_ylabel=horizontal_ylabel,
            )
            plt.axhline(0.6827, linestyle="--", linewidth=1.2, color="k", alpha=0.6)
        if test.get("series__cov2", None) is not None:
            single_model_metric_vs_t(
                r,
                "series__cov2",
                title=f"{seed_name}: {model} Coverage 2σ vs t",
                take_dy=take_dy,
                apply_db=False,
                reduce_mode="mean",
                show_titles=show_titles,
                save=save,
                out_dir=out_dir,
                fname=f"{model}__single__cov2",
                robust_ylim=robust_ylim,
                robust_pct=robust_pct,
                pin_outliers=pin_outliers,
                horizontal_ylabel=horizontal_ylabel,
            )
            plt.axhline(0.9545, linestyle="--", linewidth=1.2, color="k", alpha=0.6)

        # scatter
        scatter_mse_vs_var(
            test.get("series__mse_pt"),
            test.get("series__var_tot"),
            take_dy=take_dy,
            apply_db=use_db,
            title=f"{seed_name}: {model} MSE vs Var",
            color=_get_model_color(model),
            show_titles=show_titles,
            save=save,
            out_dir=out_dir,
            fname=f"{model}__scatter__mse_vs_var",
            horizontal_ylabel=horizontal_ylabel,
        )


# =========================
# MAIN DISPATCHER
# =========================
def gen_single_seed_fig(
    seed_dir: str | Path,
    save: bool = False,
    out_dir: Optional[str | Path] = None,
    use_db: bool = True,
    take_dy: int = 0,
    pick_model: Optional[str] = None,
    primary_pick_metric: str = "nll_set",
    max_reasonable: float = 1e6,
    make_all_single_models: bool = True,
    show_titles: bool = True,
    # NEW:
    robust_ylim: bool = False,
    robust_pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
    pin_outliers: bool = True,
    horizontal_ylabel: bool = True,
) -> None:
    _apply_mpl_style()

    seed_dir = Path(seed_dir)
    runs = load_seed_runs(seed_dir)
    if len(runs) == 0:
        raise RuntimeError(f"No runs found under seed_dir={seed_dir}")

    out_path: Optional[Path] = None
    if save:
        out_path = Path(out_dir) if out_dir is not None else (seed_dir / "_figs")
        ensure_dir(out_path)

    # ---- table
    rows, pretty = make_scalar_table(runs, sort_by="nll_set", ascending=True)
    print("\n=== Scalar table (sorted by nll_set) ===")
    print(pretty)
    if save and out_path is not None:
        save_scalar_table(rows, out_path, name="scalar_table")

    # ---- scalar bar plots
    plot_scalar_bars(
        rows,
        "nll_set",
        f"{seed_dir.name}: NLL_set (per model)",
        sort=True,
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="bars__nll_set",
        horizontal_ylabel=horizontal_ylabel,
    )
    plot_scalar_bars(
        rows,
        "mse",
        f"{seed_dir.name}: MSE (per model)",
        sort=True,
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="bars__mse",
        horizontal_ylabel=horizontal_ylabel,
    )
    # Coverage scalars (you said you already track them)
    plot_scalar_bars(
        rows,
        "cov1",
        f"{seed_dir.name}: Coverage 1σ (per model)",
        sort=True,
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="bars__cov1",
        horizontal_ylabel=horizontal_ylabel,
    )
    plot_scalar_bars(
        rows,
        "cov2",
        f"{seed_dir.name}: Coverage 2σ (per model)",
        sort=True,
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="bars__cov2",
        horizontal_ylabel=horizontal_ylabel,
    )

    # ---- pick representative run per model
    if primary_pick_metric not in ("nll_set", "nll_pt", "mse"):
        primary_pick_metric = "nll_set"

    if primary_pick_metric == "nll_set":
        best_by_model = pick_best_by_model(
            runs, primary="nll_set", secondary="nll_pt", fallback="mse", max_reasonable=max_reasonable
        )
    elif primary_pick_metric == "nll_pt":
        best_by_model = pick_best_by_model(
            runs, primary="nll_pt", secondary="nll_set", fallback="mse", max_reasonable=max_reasonable
        )
    else:
        best_by_model = pick_best_by_model(
            runs, primary="mse", secondary="nll_set", fallback="nll_pt", max_reasonable=max_reasonable
        )

    model_names = _sorted_models(list(best_by_model.keys()))
    print("\nModels:", model_names)

    # ---- mean visualization rule:
    Nt: Optional[int] = None
    for _, r in best_by_model.items():
        Nt = Nt or _get_Nt_from_test(r.test)

    if Nt == 1:
        overlay_mean_with_truth_if_Nt1(
            best_by_model,
            seed_name=seed_dir.name,
            take_dy=take_dy,
            show_titles=show_titles,
            save=save,
            out_dir=out_path,
            fname="overlay__mean_truth",
            robust_ylim=robust_ylim,
            robust_pct=robust_pct,
            pin_outliers=pin_outliers,
            horizontal_ylabel=horizontal_ylabel,
        )
    elif Nt is not None and Nt > 1:
        per_model_mean_truth_heatmaps_if_Ntgt1(
            best_by_model,
            seed_name=seed_dir.name,
            take_dy=take_dy,
            show_titles=show_titles,
            save=save,
            out_dir=out_path,
        )

    # ---- overlays for other metrics
    overlay_metric_vs_t(
        best_by_model,
        "series__mse_pt",
        title=f"{seed_dir.name}: MSE vs t (all models)",
        take_dy=take_dy,
        apply_db=use_db,
        reduce_mode="mean",
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="overlay__mse_pt",
        robust_ylim=robust_ylim,
        robust_pct=robust_pct,
        pin_outliers=pin_outliers,
        horizontal_ylabel=horizontal_ylabel,
    )
    overlay_metric_vs_t(
        best_by_model,
        "series__nll_pt",
        title=f"{seed_dir.name}: NLL_point vs t (all models)",
        take_dy=take_dy,
        apply_db=False,
        reduce_mode="mean",
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="overlay__nll_pt",
        robust_ylim=robust_ylim,
        robust_pct=robust_pct,
        pin_outliers=pin_outliers,
        horizontal_ylabel=horizontal_ylabel,
    )
    overlay_metric_vs_t(
        best_by_model,
        "series__var_tot",
        title=f"{seed_dir.name}: Var_total vs t (all models)",
        take_dy=take_dy,
        apply_db=use_db,
        reduce_mode="mean",
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="overlay__var_tot",
        robust_ylim=robust_ylim,
        robust_pct=robust_pct,
        pin_outliers=pin_outliers,
        horizontal_ylabel=horizontal_ylabel,
    )
    overlay_metric_vs_t(
        best_by_model,
        "series__var_epi",
        title=f"{seed_dir.name}: Var_epistemic vs t (all models)",
        take_dy=take_dy,
        apply_db=use_db,
        reduce_mode="mean",
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="overlay__var_epi",
        robust_ylim=robust_ylim,
        robust_pct=robust_pct,
        pin_outliers=pin_outliers,
        horizontal_ylabel=horizontal_ylabel,
    )
    overlay_metric_vs_t(
        best_by_model,
        "series__var_ale",
        title=f"{seed_dir.name}: Var_aleatoric vs t (all models)",
        take_dy=take_dy,
        apply_db=use_db,
        reduce_mode="mean",
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="overlay__var_ale",
        robust_ylim=robust_ylim,
        robust_pct=robust_pct,
        pin_outliers=pin_outliers,
        horizontal_ylabel=horizontal_ylabel,
    )

    # ---- coverage overlays if series exist
    any_cov_series = any(
        (r.test.get("series__cov1", None) is not None or r.test.get("series__cov2", None) is not None)
        for r in best_by_model.values()
    )
    if any_cov_series:
        if any(r.test.get("series__cov1", None) is not None for r in best_by_model.values()):
            overlay_metric_vs_t(
                best_by_model,
                "series__cov1",
                title=f"{seed_dir.name}: Coverage 1σ vs t (all models)",
                take_dy=take_dy,
                apply_db=False,
                reduce_mode="mean",
                show_titles=show_titles,
                save=save,
                out_dir=out_path,
                fname="overlay__cov1",
                robust_ylim=robust_ylim,
                robust_pct=robust_pct,
                pin_outliers=pin_outliers,
                horizontal_ylabel=horizontal_ylabel,
            )
            plt.axhline(0.6827, linestyle="--", linewidth=1.2, color="k", alpha=0.6)

        if any(r.test.get("series__cov2", None) is not None for r in best_by_model.values()):
            overlay_metric_vs_t(
                best_by_model,
                "series__cov2",
                title=f"{seed_dir.name}: Coverage 2σ vs t (all models)",
                take_dy=take_dy,
                apply_db=False,
                reduce_mode="mean",
                show_titles=show_titles,
                save=save,
                out_dir=out_path,
                fname="overlay__cov2",
                robust_ylim=robust_ylim,
                robust_pct=robust_pct,
                pin_outliers=pin_outliers,
                horizontal_ylabel=horizontal_ylabel,
            )
            plt.axhline(0.9545, linestyle="--", linewidth=1.2, color="k", alpha=0.6)

    # ---- overlay scatter
    overlay_scatter_mse_vs_var(
        best_by_model,
        title=f"{seed_dir.name}: MSE vs Var (overlay)",
        take_dy=take_dy,
        apply_db=use_db,
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="overlay__scatter__mse_vs_var",
        max_points_per_model=25000,
        horizontal_ylabel=horizontal_ylabel,
    )

    # ---- per-model packages
    if make_all_single_models:
        single_model_package(
            best_by_model,
            seed_name=seed_dir.name,
            use_db=use_db,
            take_dy=take_dy,
            show_titles=show_titles,
            save=save,
            out_dir=out_path,
            robust_ylim=robust_ylim,
            robust_pct=robust_pct,
            pin_outliers=pin_outliers,
            horizontal_ylabel=horizontal_ylabel,
        )

    # ---- optional: chosen model heatmaps
    chosen: Optional[RunRecord] = None
    if pick_model is not None:
        for k, r in best_by_model.items():
            if k == pick_model or k.lower() == pick_model.lower():
                chosen = r
                break
        if chosen is None:
            print(f"[warn] pick_model='{pick_model}' not found; skipping chosen details.")

    if chosen is not None:
        model = model_name_from_run(chosen)
        test = chosen.test
        heatmap_TNt(
            test.get("series__mse_pt"),
            f"{seed_dir.name}: {model} MSE_pt (T×N_t)",
            take_dy=take_dy,
            apply_db=use_db,
            show_titles=show_titles,
            xlabel=AXIS_LABELS["Nt"],
            ylabel=AXIS_LABELS["t"],
            save=save,
            out_dir=out_path,
            fname=f"{model}__heat__mse_pt",
        )
        heatmap_TNt(
            test.get("series__var_tot"),
            f"{seed_dir.name}: {model} Var_total (T×N_t)",
            take_dy=take_dy,
            apply_db=use_db,
            show_titles=show_titles,
            xlabel=AXIS_LABELS["Nt"],
            ylabel=AXIS_LABELS["t"],
            save=save,
            out_dir=out_path,
            fname=f"{model}__heat__var_tot",
        )
        heatmap_TNt(
            test.get("series__nll_pt"),
            f"{seed_dir.name}: {model} NLL_point (T×N_t)",
            take_dy=take_dy,
            apply_db=False,
            show_titles=show_titles,
            xlabel=AXIS_LABELS["Nt"],
            ylabel=AXIS_LABELS["t"],
            save=save,
            out_dir=out_path,
            fname=f"{model}__heat__nll_pt",
        )
        if test.get("series__cov1", None) is not None:
            heatmap_TNt(
                test.get("series__cov1"),
                f"{seed_dir.name}: {model} Coverage 1σ (T×N_t)",
                take_dy=take_dy,
                apply_db=False,
                show_titles=show_titles,
                xlabel=AXIS_LABELS["Nt"],
                ylabel=AXIS_LABELS["t"],
                save=save,
                out_dir=out_path,
                fname=f"{model}__heat__cov1",
            )
        if test.get("series__cov2", None) is not None:
            heatmap_TNt(
                test.get("series__cov2"),
                f"{seed_dir.name}: {model} Coverage 2σ (T×N_t)",
                take_dy=take_dy,
                apply_db=False,
                show_titles=show_titles,
                xlabel=AXIS_LABELS["Nt"],
                ylabel=AXIS_LABELS["t"],
                save=save,
                out_dir=out_path,
                fname=f"{model}__heat__cov2",
            )


# =========================
# CLI
# =========================
if __name__ == "__main__":
    # -----------------------------
    # USER CONFIG (edit these)
    # -----------------------------
    run = 'jena_climate_opt'

    if run == 'jena_climate_opt':
        seed_dir = r"C:\Users\ohaq\OneDrive - RTX\Documents\LatentTrack\results\jena_climate_opt\seed_2300"
    elif run == 'jena_climate_no_opt':
        seed_dir = r"C:\Users\ohaq\OneDrive - RTX\Documents\LatentTrack\results\jena_climate_no_opt\seed_700"
    elif run == 'synthetic_e1_opt':
        seed_dir = r"C:\Users\ohaq\OneDrive - RTX\Documents\LatentTrack\results\synthetic_e1_opt\seed_1600"
    elif run == 'synthetic_e1_no_opt':
        seed_dir = r"C:\Users\ohaq\OneDrive - RTX\Documents\LatentTrack\results\synthetic_e1_no_opt\seed_1100"

    save = True
    out_dir = None              # or r"...\_figs"
    use_db = False              # dB scale for MSE / variance
    take_dy = 0
    pick_model = None           # e.g. "LT-Structured"
    primary_pick_metric = "nll_set"
    max_reasonable = 1e6

    make_all_single_models = True
    show_titles = False

    # -----------------------------
    # ROBUST VISUALIZATION CONTROLS
    # -----------------------------
    robust_ylim = True          # <<< THIS TURNS IT ON
    robust_pct = (0.0, 99.5)    # percentile clipping
    pin_outliers = False         # annotate clipped points
    horizontal_ylabel = True    # paper-style y-labels

    # -----------------------------
    # RUN
    # -----------------------------
    gen_single_seed_fig(
        seed_dir=seed_dir,
        save=save,
        out_dir=out_dir,
        use_db=use_db,
        take_dy=take_dy,
        pick_model=pick_model,
        primary_pick_metric=primary_pick_metric,
        max_reasonable=max_reasonable,
        make_all_single_models=make_all_single_models,
        show_titles=show_titles,
        robust_ylim=robust_ylim,
        robust_pct=robust_pct,
        pin_outliers=pin_outliers,
        horizontal_ylabel=horizontal_ylabel,
    )