# utils/gen_single_seed_figs.py
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import matplotlib.patches as mpatches

from utils.metrics_loader import MetricsLoader, RunRecord


# =========================
# GLOBAL STYLE KNOBS
# =========================
FIG_DPI = 300
TITLE_FONTSIZE = 12
LABEL_FONTSIZE = 10
TICK_FONTSIZE = 9
LEGEND_FONTSIZE = 9

# Dense long time-series: thinner helps a lot
LINEWIDTH = 1.0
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
# ROBUST / TEMPORAL METRICS KNOBS
# =========================
TRIM_PCT_DEFAULT = 1.0          # trimmed mean removes TRIM_PCT_DEFAULT% from each tail
WINSORIZE_PCT_DEFAULT = 1.0     # set >0 if you also want winsorization

# Time-at-risk thresholds:
# Option A (recommended): global percentile threshold across all models for fairness
TAR_GLOBAL_PCT = 99.0  # threshold = global percentile of the metric (per-timestep values) across models
# Option B: fixed thresholds (in dB if apply_db=True for MSE/Var)
TAR_FIXED_THRESHOLDS_DB = {
    "series__mse_pt": 10.0,     # example: "bad" if MSE_dB > 10
    "series__var_tot": 20.0,    # example
    "series__nll_pt": 5.0,      # NLL is not dB
}

# Calibration binning
CALIB_NUM_BINS = 25
CALIB_MIN_COUNT_PER_BIN = 30   # ignore bins with too few points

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
    # predictive mean given current input and past data (filtering-style)
    "mean": r"$\mathbb{E}[y_t \mid x_t, \mathcal{D}_{1:t-1}]$",
    "Nt": r"$N_t$",
}

# Paper-ready ylabels for common series keys
METRIC_YLABELS: Dict[str, str] = {
    "series__mse_pt": r"$\mathrm{MSE}$",
    "series__nll_pt": r"$\mathrm{NLL}$",
    "series__nll_set": r"$\mathrm{NLL}$",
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


def slice_time_window(
    t: np.ndarray,
    *series: np.ndarray,
    t_start: Optional[float] = None,
    t_stop: Optional[float] = None,
    max_points: Optional[int] = None,
) -> Tuple[np.ndarray, List[np.ndarray]]:
    """
    Slice time + aligned series to [t_start, t_stop],
    and optionally decimate to at most max_points.
    """
    t = np.asarray(t)
    mask = np.ones_like(t, dtype=bool)
    if t_start is not None:
        mask &= (t >= t_start)
    if t_stop is not None:
        mask &= (t <= t_stop)

    tt = t[mask]
    out = [np.asarray(s)[mask] for s in series]

    if max_points is not None and tt.size > max_points and max_points > 0:
        step = int(np.ceil(tt.size / max_points))
        idx = np.arange(0, tt.size, step)
        tt = tt[idx]
        out = [s[idx] for s in out]

    return tt, out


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
    db = r" (dB)" if apply_db else ""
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

# =========================
# ROBUST / TEMPORAL METRICS
# =========================
def trimmed_mean(x: np.ndarray, trim_pct: float = TRIM_PCT_DEFAULT) -> Optional[float]:
    """One-sided trimmed mean; trims trim_pct% from each tail."""
    x = np.asarray(x).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    if trim_pct <= 0:
        return float(np.mean(x))
    lo, hi = np.percentile(x, [0.0, 100.0 - trim_pct])
    xx = x[x <= hi]
    if xx.size == 0:
        return None
    return float(np.mean(xx))


def winsorized_mean(x: np.ndarray, winsor_pct: float = WINSORIZE_PCT_DEFAULT) -> Optional[float]:
    """One-sided winsorized mean; clamps to [p, 100-p] percentiles."""
    x = np.asarray(x).reshape(-1)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return None
    if winsor_pct <= 0:
        return float(np.mean(x))
    lo, hi = np.percentile(x, [0.0, 100.0 - winsor_pct])
    xw = np.clip(x, lo, hi)
    return float(np.mean(xw))


def time_at_risk(x: np.ndarray, threshold: float) -> Optional[float]:
    """Fraction of finite timesteps where x > threshold."""
    x = np.asarray(x).reshape(-1)
    mask = np.isfinite(x)
    if np.sum(mask) == 0:
        return None
    return float(np.mean(x[mask] > threshold))


def _collect_series_by_model(
    best_by_model: Dict[str, RunRecord],
    metric_key: str,
    take_dy: int = 0,
    reduce_mode: str = "mean",
    apply_db: bool = False,
    t_start: Optional[float] = None,
    t_stop: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Return dict model -> series(T,) sliced to [t_start,t_stop]."""
    out: Dict[str, np.ndarray] = {}
    for model in _sorted_models(list(best_by_model.keys())):
        r = best_by_model[model]
        test = r.test
        t = test.get("series__t", None)
        arr = test.get(metric_key, None)
        if t is None or arr is None:
            continue
        t = np.asarray(t)
        s = reduce_over_Nt(arr, take_dy=take_dy, mode=reduce_mode)
        if s is None:
            continue
        if apply_db:
            s = to_db(s)
        tt, (ss,) = slice_time_window(t, s, t_start=t_start, t_stop=t_stop, max_points=None)
        out[model] = np.asarray(ss)
    return out

def build_winner_grid(ranks_all: np.ndarray) -> np.ndarray:
    """
    ranks_all: (T_valid, M) where rank=1 is best
    returns: (M, T_valid) binary grid (1 = winner)
    """
    winners = (ranks_all == 1).astype(float)
    return winners.T  # (M, T)

def compute_rank_matrix(
    series_by_model: Dict[str, np.ndarray],
    ascending: bool = True,
) -> Tuple[List[str], np.ndarray]:
    """
    Returns:
      models: list of model names (sorted)
      R: (T, M) rank matrix, where R[t,j] is rank (1=best) or NaN if invalid at t.
    """
    models = _sorted_models(list(series_by_model.keys()))
    if len(models) < 2:
        return models, np.zeros((0, len(models)))

    T = min(len(series_by_model[m]) for m in models)
    if T <= 0:
        return models, np.zeros((0, len(models)))

    X = np.stack([np.asarray(series_by_model[m])[:T] for m in models], axis=1)  # (T,M)
    finite = np.isfinite(X)

    R = np.full((T, len(models)), np.nan, dtype=float)

    for t in range(T):
        ok = finite[t, :]
        if np.sum(ok) < 2:
            continue
        vals = X[t, ok]
        idxs = np.where(ok)[0]

        order = np.argsort(vals) if ascending else np.argsort(-vals)
        rank_pos = np.empty_like(order)
        rank_pos[order] = np.arange(1, len(order) + 1)  # 1..K

        R[t, idxs] = rank_pos.astype(float)

    return models, R


def per_time_rank_stats(
    series_by_model: Dict[str, np.ndarray],
    ascending: bool = True,
) -> Dict[str, Dict[str, float]]:
    """
    Compute per-time rankings across models.
    Returns per-model dict with:
      - pct_rank1, pct_rank2 (in %)
      - mean_rank
      - valid_T
    """
    models = _sorted_models(list(series_by_model.keys()))
    if len(models) == 0:
        return {}

    # align T by min length (safe, since windowing could differ)
    T = min(len(series_by_model[m]) for m in models)
    if T <= 0:
        return {}

    X = np.stack([series_by_model[m][:T] for m in models], axis=1)  # (T,M)
    finite = np.isfinite(X)

    stats: Dict[str, Dict[str, float]] = {}
    for j, m in enumerate(models):
        stats[m] = {"pct_rank1": 0.0, "pct_rank2": 0.0, "mean_rank": np.nan, "valid_T": 0.0}

    ranks_all = []
    for i in range(T):
        row = X[i, :]
        ok = finite[i, :]
        if np.sum(ok) < 2:
            continue
        vals = row[ok]
        idxs = np.where(ok)[0]

        order = np.argsort(vals) if ascending else np.argsort(-vals)
        # ranks: 1..K among valid models at this timestep
        rank_pos = np.empty_like(order)
        rank_pos[order] = np.arange(1, len(order) + 1)

        # write back
        rrow = np.full(X.shape[1], np.nan)
        rrow[idxs] = rank_pos
        ranks_all.append(rrow)

    if len(ranks_all) == 0:
        return stats

    R = np.stack(ranks_all, axis=0)  # (T_valid, M)
    
    # Store stats
    for j, m in enumerate(models):
        rj = R[:, j]
        rj = rj[np.isfinite(rj)]
        if rj.size == 0:
            continue
        stats[m]["pct_rank1"] = float(100.0 * np.mean(rj == 1))
        stats[m]["pct_rank2"] = float(100.0 * np.mean(rj <= 2))
        stats[m]["mean_rank"] = float(np.mean(rj))
        stats[m]["valid_T"] = float(rj.size)

    return stats

def plot_winner_grid(
    ax,
    winner_grid,
    model_names,
    t_vals=None,
):
    im = ax.imshow(
        winner_grid,
        aspect="auto",
        interpolation="nearest",
        cmap="Greys",   # clean, paper-safe
    )

    ax.set_yticks(np.arange(len(model_names)))
    ax.set_yticklabels(model_names)
    ax.set_xlabel(r"$t$")
    ax.set_title("Temporal winner (rank = 1)")

    # Optional: subtle gridlines
    ax.set_yticks(np.arange(-0.5, len(model_names), 1), minor=True)
    ax.grid(which="minor", axis="y", alpha=0.3)

def plot_rank_grid(
    models: List[str],
    R: np.ndarray,
    title: str,
    *,
    top_n: Optional[int] = None,   # show only ranks 1..top_n (computed against all models)
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: str = "rank_grid",
    figsize: Tuple[float, float] = (10, 4),
    dpi: int = 300,
    key_fontsize: int = 9,
    key_ncol: int = 1,
    key_left_pad: float = 0.38,    # fraction of figure width reserved for the key (increase if needed)
) -> None:
    """
    Rank grid heatmap.

    Rows = ranks (1=best), columns = time.
    Cell color = model occupying that rank at that time.

    models: list[str] length M (order matches columns of R)
    R: (T, M) rank matrix (1 = best), NaN allowed
    top_n: if provided, only plot ranks 1..top_n (ranking still computed vs all models)
    """
    M = len(models)
    if M == 0 or R is None or np.asarray(R).size == 0:
        print("[skip rank grid] empty models or R")
        return

    R = np.asarray(R)
    if R.ndim != 2 or R.shape[1] != M:
        raise ValueError(f"Expected R shape (T,{M}), got {R.shape}")

    T = int(R.shape[0])

    # how many ranks to display
    K = M if top_n is None else int(np.clip(int(top_n), 1, M))

    # grid[r, t] = model_index holding rank (r+1) at time t
    grid = np.full((K, T), -1, dtype=np.int32)
    for j in range(M):
        r0 = R[:, j] - 1.0  # 0-based ranks
        good = np.isfinite(r0) & (r0 >= 0) & (r0 < K)
        if not np.any(good):
            continue
        rr = r0[good].astype(np.int32)
        tt = np.where(good)[0].astype(np.int32)
        grid[rr, tt] = j

    # colormap (model colors)
    colors = [MODEL_COLORS.get(m, _get_model_color(m)) for m in models]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(np.arange(-0.5, M + 0.5, 1), cmap.N)

    fig, ax = plt.subplots(figsize=figsize, dpi=dpi)

    ax.imshow(
        grid,
        aspect="auto",
        interpolation="nearest",
        origin="lower",
        cmap=cmap,
        norm=norm,
    )

    ax.set_yticks(np.arange(K))
    ax.set_yticklabels([str(i) for i in range(1, K + 1)])
    ax.set_ylabel("Rank")
    ax.set_xlabel(r"$t$")

    if show_titles:
        ax.set_title(title)

    # --- KEY: place it in figure space on the LEFT, never on the axes ---
    handles = [mpatches.Patch(color=colors[i], label=models[i]) for i in range(M)]

    # reserve left margin, then place legend within that margin
    fig.subplots_adjust(left=key_left_pad, right=0.98, top=0.92, bottom=0.18)

    fig.legend(
        handles=handles,
        loc="center left",
        bbox_to_anchor=(0.02, 0.5),  # figure coords
        frameon=True,
        fontsize=key_fontsize,
        ncol=key_ncol,
        borderaxespad=0.0,
    )

    savefig_maybe(save, out_dir, fname)
    plt.show()

def calibration_conditioned_curve(
    mse_pt_T: Any,
    var_tot_T: Any,
    take_dy: int = 0,
    apply_db: bool = True,
    num_bins: int = CALIB_NUM_BINS,
    min_count: int = CALIB_MIN_COUNT_PER_BIN,
) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """
    Bin by predicted variance and compute E[MSE | var-bin].
    Returns (bin_centers, mean_mse_in_bin, count_in_bin).
    """
    flat = _flatten_mse_var(mse_pt_T, var_tot_T, take_dy=take_dy, apply_db=apply_db)
    if flat is None:
        return None
    mse_flat, var_flat = flat
    if mse_flat.size == 0:
        return None

    # define bins on var
    vmin, vmax = np.percentile(var_flat, [1.0, 99.0])
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = float(np.min(var_flat)), float(np.max(var_flat))
        if vmin == vmax:
            return None

    edges = np.linspace(vmin, vmax, num_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])

    mean_mse = np.full(num_bins, np.nan)
    counts = np.zeros(num_bins, dtype=int)

    for b in range(num_bins):
        mask = (var_flat >= edges[b]) & (var_flat < edges[b + 1])
        mb = mse_flat[mask]
        mb = mb[np.isfinite(mb)]
        counts[b] = int(mb.size)
        if mb.size >= min_count:
            mean_mse[b] = float(np.mean(mb))

    return centers, mean_mse, counts.astype(float)


def plot_calibration_conditioned_error(
    best_by_model: Dict[str, RunRecord],
    title: str,
    metric_pair: Tuple[str, str] = ("series__mse_pt", "series__var_tot"),
    take_dy: int = 0,
    apply_db: bool = True,
    models_subset: Optional[List[str]] = None,
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: str = "calib__mse_given_var",
    horizontal_ylabel: bool = True,
) -> None:
    """
    For each model: bin by var_tot and plot mean MSE per var-bin.
    """
    mse_key, var_key = metric_pair

    plt.figure(figsize=DEFAULT_FIGSIZE_SCAT)

    models = _sorted_models(list(best_by_model.keys()))
    if models_subset is not None:
        keep = set(models_subset)
        models = [m for m in models if m in keep]

    any_plotted = False
    for model in models:
        r = best_by_model[model]
        test = r.test
        curve = calibration_conditioned_curve(
            test.get(mse_key),
            test.get(var_key),
            take_dy=take_dy,
            apply_db=apply_db,
            num_bins=CALIB_NUM_BINS,
            min_count=CALIB_MIN_COUNT_PER_BIN,
        )
        if curve is None:
            continue
        centers, mean_mse, counts = curve
        mask = np.isfinite(mean_mse)
        if np.sum(mask) < 2:
            continue

        plt.plot(
            centers[mask],
            mean_mse[mask],
            label=model,
            color=_get_model_color(model),
            alpha=0.95,
        )
        any_plotted = True

    if not any_plotted:
        plt.close()
        print(f"[skip calib] {title}: nothing to plot")
        return

    if show_titles:
        plt.title(_maybe_title(title + (" (dB)" if apply_db else ""), show_titles))

    xlab = METRIC_YLABELS["series__var_tot"] + (r" (dB)" if apply_db else "")
    ylab = METRIC_YLABELS["series__mse_pt"] + (r" (dB)" if apply_db else "")

    plt.xlabel(xlab)
    _set_ylabel_pretty(r"$\mathbb{E}[\mathrm{MSE} \mid \sigma^2]$" + (r" (dB)" if apply_db else ""), horizontal=horizontal_ylabel)
    plt.grid(alpha=GRID_ALPHA)
    plt.legend(loc="best")
    plt.tight_layout()
    savefig_maybe(save, out_dir, fname)
    plt.show()


def save_robust_metrics_table(
    rows: List[Dict[str, Any]],
    out_dir: Path,
    name: str = "robust_temporal_metrics",
) -> None:
    """Save CSV+JSON for robust metrics."""
    if not rows:
        return
    ensure_dir(out_dir)
    import csv
    csv_path = out_dir / f"{_safe_name(name)}.csv"
    keys = list(rows[0].keys())
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    (out_dir / f"{_safe_name(name)}.json").write_text(json.dumps(rows, indent=2))

# =========================
# PIT (CALIBRATION) PLOTS
# =========================
def _pit_from_samples(y: np.ndarray, mu_samps: np.ndarray) -> np.ndarray:
    """
    Empirical PIT from predictive samples.
    y:       (T,Nt[,Dy]) or (T,Nt) or (T,)
    mu_samps:(T,K,Nt[,Dy]) or (T,K,Nt) or (T,K)
    Returns PIT flattened over (T,Nt[,Dy]).
    """
    y = np.asarray(y)
    mu_samps = np.asarray(mu_samps)

    # make y shape (T,Nt,Dy) consistently
    if y.ndim == 1:
        y3 = y[:, None, None]
    elif y.ndim == 2:
        y3 = y[:, :, None]
    elif y.ndim == 3:
        y3 = y
    else:
        raise ValueError(f"Unexpected y shape {y.shape}")

    # make mu_samps shape (T,K,Nt,Dy)
    if mu_samps.ndim == 2:
        ms4 = mu_samps[:, :, None, None]
    elif mu_samps.ndim == 3:
        ms4 = mu_samps[:, :, :, None]
    elif mu_samps.ndim == 4:
        ms4 = mu_samps
    else:
        raise ValueError(f"Unexpected mu_samps shape {mu_samps.shape}")

    # broadcast y into (T,K,Nt,Dy)
    # PIT = (1/K) sum_k 1[ mu_k <= y ] (randomized tie-breaker optional; ignore for now)
    K = ms4.shape[1]
    pit = (ms4 <= y3[:, None, :, :]).mean(axis=1)  # (T,Nt,Dy)
    pit = pit.reshape(-1)
    pit = pit[np.isfinite(pit)]
    return pit


def _pit_from_gaussian(y: np.ndarray, mean: np.ndarray, var_tot: np.ndarray) -> np.ndarray:
    """
    Gaussian PIT: PIT = Phi((y-mean)/sqrt(var)).
    Uses error function; no scipy needed.
    y/mean/var_tot can be (T,Nt[,Dy]) / (T,Nt) / (T,)
    Returns PIT flattened over (T,Nt[,Dy]).
    """
    y = np.asarray(y)
    mean = np.asarray(mean)
    var_tot = np.asarray(var_tot)

    # align to (T,Nt,Dy)
    def to_3(a: np.ndarray) -> np.ndarray:
        if a.ndim == 1:
            return a[:, None, None]
        if a.ndim == 2:
            return a[:, :, None]
        if a.ndim == 3:
            return a
        raise ValueError(f"Unexpected shape {a.shape}")

    y3 = to_3(y)
    m3 = to_3(mean)
    v3 = to_3(var_tot)

    z = (y3 - m3) / np.sqrt(np.maximum(v3, DB_EPS))
    # Phi(z) = 0.5 * (1 + erf(z/sqrt(2)))
    pit = 0.5 * (1.0 + np.erf(z / np.sqrt(2.0)))
    pit = pit.reshape(-1)
    pit = pit[np.isfinite(pit)]
    return pit


def plot_pit_histograms(
    best_by_model: Dict[str, RunRecord],
    title: str,
    take_dy: int = 0,
    models_subset: Optional[List[str]] = None,
    num_bins: int = 25,
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: str = "calib__pit_hist",
) -> None:
    """
    PIT histogram per model.
    Preference order:
      1) empirical PIT using series__mu_samps (predictive samples)
      2) Gaussian PIT using series__mean and series__var_tot
    """
    plt.figure(figsize=DEFAULT_FIGSIZE_WIDE)

    models = _sorted_models(list(best_by_model.keys()))
    if models_subset is not None:
        keep = set(models_subset)
        models = [m for m in models if m in keep]

    any_plotted = False
    for model in models:
        r = best_by_model[model]
        test = r.test

        y = test.get("series__y", None)
        if y is None:
            continue

        # select dy if present
        Y = np.asarray(y)
        if Y.ndim == 3:
            Y = Y[:, :, take_dy]  # (T,Nt)
        # else keep (T,Nt) or (T,)

        mu_samps = test.get("series__mu_samps", None)
        if mu_samps is not None:
            MS = np.asarray(mu_samps)
            # if MS has Dy, select it
            if MS.ndim == 4:
                MS = MS[:, :, :, take_dy]  # (T,K,Nt)
            pit = _pit_from_samples(Y, MS)
        else:
            mean = test.get("series__mean", None)
            var_tot = test.get("series__var_tot", None)
            if mean is None or var_tot is None:
                continue
            M = np.asarray(mean)
            V = np.asarray(var_tot)
            if M.ndim == 3:
                M = M[:, :, take_dy]
            if V.ndim == 3:
                V = V[:, :, take_dy]
            pit = _pit_from_gaussian(Y, M, V)

        if pit.size == 0:
            continue

        plt.hist(
            pit,
            bins=num_bins,
            range=(0.0, 1.0),
            density=True,
            alpha=0.25,
            color=_get_model_color(model),
            label=model,
        )
        any_plotted = True

    if not any_plotted:
        plt.close()
        print(f"[skip PIT] {title}: nothing to plot")
        return

    # Uniform density reference line = 1 on [0,1]
    xs = np.linspace(0.0, 1.0, 200)
    plt.plot(xs, np.ones_like(xs), linestyle="--", linewidth=1.0, color="k", alpha=0.8, label="uniform")

    if show_titles:
        plt.title(_maybe_title(title, show_titles))

    plt.xlabel(r"$u$ (PIT)")
    _set_ylabel_pretty(r"$p(u)$", horizontal=True)
    plt.grid(alpha=GRID_ALPHA)
    plt.legend(loc="best", ncol=2)
    plt.tight_layout()
    savefig_maybe(save, out_dir, fname)
    plt.show()

def plot_metric_bars_from_rows(
    rows: List[Dict[str, Any]],
    key: str,
    title: str,
    sort_desc: bool = True,
    show_titles: bool = True,
    save: bool = False,
    out_dir: Optional[Path] = None,
    fname: Optional[str] = None,
) -> None:
    xs, ys = [], []
    for d in rows:
        v = _finite_float(d.get(key, None))
        if v is None:
            continue
        xs.append(d["model"])
        ys.append(float(v))

    if not xs:
        print(f"[skip robust bars] {key}: no finite values")
        return

    order = np.argsort(np.array(ys))
    if sort_desc:
        order = order[::-1]
    xs = [xs[i] for i in order]
    ys = [ys[i] for i in order]

    plt.figure(figsize=(10, 4))
    plt.bar(xs, ys, color=[_get_model_color(m) for m in xs])

    if show_titles:
        plt.title(_maybe_title(title, show_titles))

    _set_ylabel_pretty(r"$" + key.replace("_", r"\_") + r"$", horizontal=True)
    plt.xticks(rotation=30, ha="right")
    plt.grid(axis="y", alpha=GRID_ALPHA)
    plt.tight_layout()

    if fname is None:
        fname = f"bars__{_safe_name(key)}"
    savefig_maybe(save, out_dir, fname)
    plt.show()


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

def _finite_1d(x: Any) -> np.ndarray:
    """Return finite float array (1D). NaN/inf removed."""
    if x is None:
        return np.asarray([], dtype=float)
    a = np.asarray(x, dtype=float).reshape(-1)
    return a[np.isfinite(a)]

def upper_tail_trim_stats(x: Any, trim_pct: float = 1.0) -> Dict[str, float]:
    """
    Upper-tail trimming only.

    trim_pct is a PERCENT:
      1.0  -> trim top 1%
      10.0 -> trim top 10%
      0.0  -> no trimming

    Uses a non-interpolated quantile (method='higher').
    """
    a = _finite_1d(x)
    n = a.size
    if n == 0 or trim_pct <= 0.0:
        return dict(
            mean=float(np.mean(a)) if n else np.nan,
            median=float(np.median(a)) if n else np.nan,
            out_n=0,
            out_frac=0.0,
            out_mean=np.nan,
            out_median=np.nan,
            q_hi=np.nan,
        )

    trim_frac = trim_pct / 100.0
    q_hi = float(np.quantile(a, 1.0 - trim_frac, method="higher"))

    keep = a[a <= q_hi]
    out  = a[a >  q_hi]

    return dict(
        mean=float(np.mean(keep)) if keep.size else np.nan,
        median=float(np.median(keep)) if keep.size else np.nan,
        out_n=int(out.size),
        out_frac=float(out.size / n),
        out_mean=float(np.mean(out)) if out.size else np.nan,
        out_median=float(np.median(out)) if out.size else np.nan,
        q_hi=q_hi,
    )


def upper_tail_winsor_stats(x: Any, winsor_pct: float = 1.0) -> Dict[str, float]:
    """
    Upper-tail winsorization only.

    winsor_pct is a PERCENT:
      1.0  -> winsor top 1%
      10.0 -> winsor top 10%
      0.0  -> no winsorization

    Uses a non-interpolated quantile (method='higher').
    """
    a = _finite_1d(x)
    n = a.size
    if n == 0 or winsor_pct <= 0.0:
        return dict(
            mean=float(np.mean(a)) if n else np.nan,
            median=float(np.median(a)) if n else np.nan,
            out_n=0,
            out_frac=0.0,
            out_mean=np.nan,
            out_median=np.nan,
            q_hi=np.nan,
        )

    winsor_frac = winsor_pct / 100.0
    q_hi = float(np.quantile(a, 1.0 - winsor_frac, method="higher"))

    out = a[a > q_hi]
    b = a.copy()
    b[b > q_hi] = q_hi

    return dict(
        mean=float(np.mean(b)),
        median=float(np.median(b)),
        out_n=int(out.size),
        out_frac=float(out.size / n),
        out_mean=float(np.mean(out)) if out.size else np.nan,
        out_median=float(np.median(out)) if out.size else np.nan,
        q_hi=q_hi,
    )


def make_rep_seed_temporal_table(
    best_by_model: Dict[str, "RunRecord"],
    *,
    seed_name: str,
    take_dy: int = 0,
    use_db_for_mse_var: bool = True,
    t_start: Optional[float] = None,
    t_stop: Optional[float] = None,
    trim_pct: float = 0.10,
    winsor_pct: float = 0.10,
) -> Tuple[List[Dict[str, Any]], str]:
    """
    Representative-seed temporal summary table.

    Windowed over time t ∈ [t_start, t_stop] (inclusive-ish depending on your slicer).

    For each metric (MSE, NLL, Var):
      - global mean / median over time
      - upper-tail trimmed mean / median (removes ONLY large outliers)
      - upper-tail winsorized mean / median (clips ONLY large outliers)
      - outlier diagnostics (tail points trimmed out): count, fraction, mean, median
      - temporal rank stats: % rank-1, % rank<=2, mean-rank (per-time)

    Notes:
      - Jena has N_t=1; still uses your reducer and windowing for consistency.
      - MSE/Var can be converted to dB; NLL is kept linear.
    """

    # -------------------------
    # collect aligned series (already windowed inside helper)
    # -------------------------
    mse_series = _collect_series_by_model(
        best_by_model,
        "series__mse_pt",
        take_dy=take_dy,
        reduce_mode="mean",
        apply_db=use_db_for_mse_var,
        t_start=t_start,
        t_stop=t_stop,
    )
    nll_series = _collect_series_by_model(
        best_by_model,
        "series__nll_pt",
        take_dy=take_dy,
        reduce_mode="mean",
        apply_db=False,
        t_start=t_start,
        t_stop=t_stop,
    )
    var_series = _collect_series_by_model(
        best_by_model,
        "series__var_tot",
        take_dy=take_dy,
        reduce_mode="mean",
        apply_db=use_db_for_mse_var,
        t_start=t_start,
        t_stop=t_stop,
    )

    # -------------------------
    # rank stats (per time step): lower is better
    # -------------------------
    mse_rank = per_time_rank_stats(mse_series, ascending=True)
    nll_rank = per_time_rank_stats(nll_series, ascending=True)
    var_rank = per_time_rank_stats(var_series, ascending=True)

    # -------------------------
    # helper: scalar summaries on the time series
    # upper-tail only trim/winsor
    # -------------------------
    def _summ(a: Any) -> Dict[str, float]:
        x = _finite_1d(a)
        if x.size == 0:
            return dict(
                mean=np.nan,
                median=np.nan,
                trim_mean=np.nan,
                trim_med=np.nan,
                wins_mean=np.nan,
                wins_med=np.nan,
                out_n=0,
                out_frac=0.0,
                out_mean=np.nan,
                out_median=np.nan,
            )

        g_mean = float(np.mean(x))
        g_med = float(np.median(x))

        t = upper_tail_trim_stats(x, trim_pct=trim_pct)       # removes x > q_hi
        w = upper_tail_winsor_stats(x, winsor_pct=winsor_pct) # clips x > q_hi to q_hi

        # define "outliers" via trimming rule (cleanest interpretation)
        return dict(
            mean=g_mean,
            median=g_med,
            trim_mean=float(t["mean"]),
            trim_med=float(t["median"]),
            wins_mean=float(w["mean"]),
            wins_med=float(w["median"]),
            out_n=int(t["out_n"]),
            out_frac=float(t["out_frac"]),
            out_mean=float(t["out_mean"]),
            out_median=float(t["out_median"]),
        )

    # -------------------------
    # assemble rows
    # -------------------------
    rows: List[Dict[str, Any]] = []

    models = _sorted_models(list(best_by_model.keys()))
    for model in models:
        row: Dict[str, Any] = {"seed": seed_name, "model": model}

        # ---- MSE
        if model in mse_series:
            s = _summ(mse_series[model])
            row.update(
                {
                    "mse_mean": s["mean"],
                    "mse_median": s["median"],
                    "mse_trim_mean": s["trim_mean"],
                    "mse_trim_median": s["trim_med"],
                    "mse_wins_mean": s["wins_mean"],
                    "mse_wins_median": s["wins_med"],
                    "mse_out_n": s["out_n"],
                    "mse_out_frac": s["out_frac"],
                    "mse_out_mean": s["out_mean"],
                    "mse_out_median": s["out_median"],
                }
            )
        if model in mse_rank:
            row.update(
                {
                    "mse_pct_rank1": mse_rank[model]["pct_rank1"],
                    "mse_pct_rank2": mse_rank[model]["pct_rank2"],
                    "mse_mean_rank": mse_rank[model]["mean_rank"],
                }
            )

        # ---- NLL
        if model in nll_series:
            s = _summ(nll_series[model])
            row.update(
                {
                    "nll_mean": s["mean"],
                    "nll_median": s["median"],
                    "nll_trim_mean": s["trim_mean"],
                    "nll_trim_median": s["trim_med"],
                    "nll_wins_mean": s["wins_mean"],
                    "nll_wins_median": s["wins_med"],
                    "nll_out_n": s["out_n"],
                    "nll_out_frac": s["out_frac"],
                    "nll_out_mean": s["out_mean"],
                    "nll_out_median": s["out_median"],
                }
            )
        if model in nll_rank:
            row.update(
                {
                    "nll_pct_rank1": nll_rank[model]["pct_rank1"],
                    "nll_pct_rank2": nll_rank[model]["pct_rank2"],
                    "nll_mean_rank": nll_rank[model]["mean_rank"],
                }
            )

        # ---- VAR
        if model in var_series:
            s = _summ(var_series[model])
            row.update(
                {
                    "var_mean": s["mean"],
                    "var_median": s["median"],
                    "var_trim_mean": s["trim_mean"],
                    "var_trim_median": s["trim_med"],
                    "var_wins_mean": s["wins_mean"],
                    "var_wins_median": s["wins_med"],
                    "var_out_n": s["out_n"],
                    "var_out_frac": s["out_frac"],
                    "var_out_mean": s["out_mean"],
                    "var_out_median": s["out_median"],
                }
            )
        if model in var_rank:
            row.update(
                {
                    "var_pct_rank1": var_rank[model]["pct_rank1"],
                    "var_pct_rank2": var_rank[model]["pct_rank2"],
                    "var_mean_rank": var_rank[model]["mean_rank"],
                }
            )

        rows.append(row)

    # -------------------------
    # sort rows for readability:
    # primary: MSE %rank1 desc
    # secondary: NLL %rank1 desc
    # tertiary: NLL trimmed mean asc
    # -------------------------
    def _as_finite(v: Any, default: float) -> float:
        try:
            vv = float(v)
        except Exception:
            return default
        return vv if np.isfinite(vv) else default

    def _k(d: Dict[str, Any]) -> Tuple[float, float, float]:
        r1m = _as_finite(d.get("mse_pct_rank1", None), -1e9)
        r1n = _as_finite(d.get("nll_pct_rank1", None), -1e9)
        nlt = _as_finite(d.get("nll_trim_mean", None), 1e9)
        return (-r1m, -r1n, nlt)

    rows_sorted = sorted(rows, key=_k)

    # -------------------------
    # pretty print (compact): choose paper-facing cols
    # (edit freely)
    # -------------------------
    cols = [
        "model",
        "mse_mean", "mse_trim_mean", "mse_wins_mean", "mse_pct_rank1", "mse_pct_rank2",
        "nll_mean", "nll_trim_mean", "nll_wins_mean", "nll_out_frac", "nll_out_mean", "nll_pct_rank1", "nll_pct_rank2",
        "var_trim_mean",
    ]

    colw = {c: max(len(c), 12) for c in cols}
    for r in rows_sorted:
        colw["model"] = max(colw["model"], len(str(r.get("model", ""))))

    lines: List[str] = []
    lines.append(" | ".join([c.ljust(colw[c]) for c in cols]))
    lines.append("-" * (sum(colw[c] for c in cols) + 3 * (len(cols) - 1)))
    for r in rows_sorted:
        lines.append(" | ".join([fmt_scalar(r.get(c, None)).ljust(colw[c]) for c in cols]))

    header = (
        f"\n=== Rep-seed temporal table: {seed_name} "
        f"(window t∈[{t_start},{t_stop}] | upper-tail trim={trim_pct:.2f} | upper-tail winsor={winsor_pct:.2f} | "
        f"MSE/Var dB={use_db_for_mse_var}) ==="
    )
    return rows_sorted, header + "\n" + "\n".join(lines)


def save_rep_seed_temporal_table(
    rows: List[Dict[str, Any]],
    *,
    out_dir: "Path",
    seed_name: str,
    name_prefix: str = "rep_seed_temporal_table",
) -> None:
    # Uses your existing CSV/JSON writer
    save_scalar_table(rows, out_dir, name=f"{name_prefix}__{seed_name}")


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
    # robust visualization
    robust_ylim: bool = False,
    robust_pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
    pin_outliers: bool = True,
    horizontal_ylabel: bool = True,
    # NEW: time window / decimation
    t_start: Optional[float] = None,
    t_stop: Optional[float] = None,
    max_points: Optional[int] = 6000,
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

    #TODO DELETE THIS
    # idx = [0, 2, 3]; models = [models[n] for n in idx]
    # models = []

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

        tt, (ss,) = slice_time_window(t, s, t_start=t_start, t_stop=t_stop, max_points=max_points)

        c = _get_model_color(model)
        plt.plot(tt, ss, label=model, color=c, alpha=0.95)
        plotted.append((tt, ss, c))
        series_for_ylim.append(ss)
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
    robust_ylim: bool = False,
    robust_pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
    pin_outliers: bool = True,
    horizontal_ylabel: bool = True,
    # NEW: window / decimate
    t_start: Optional[float] = None,
    t_stop: Optional[float] = None,
    max_points: Optional[int] = 6000,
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

    # truth first (windowed)
    if truth_t is not None and truth_y is not None:
        Y = np.asarray(truth_y)
        if Y.ndim == 3:
            Y2 = Y[:, :, take_dy]
        elif Y.ndim == 2:
            Y2 = Y
        else:
            Y2 = None

        if Y2 is not None and Y2.shape[1] == 1:
            y_line = Y2[:, 0]
            tt, (yy,) = slice_time_window(
                truth_t, y_line, t_start=t_start, t_stop=t_stop, max_points=max_points
            )
            plt.plot(tt, yy, color="k", linestyle="--", linewidth=1.2, label="truth")

    models = _sorted_models(list(best_by_model.keys()))
    any_plotted = False
    plotted: List[Tuple[np.ndarray, np.ndarray, str]] = []
    series_for_ylim: List[np.ndarray] = []

    #TODO DELETE THIS
    # idx = [0, 2, 3]; models = [models[n] for n in idx]
    # models = []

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
        tt, (yy,) = slice_time_window(t, y, t_start=t_start, t_stop=t_stop, max_points=max_points)

        c = _get_model_color(model)
        plt.plot(tt, yy, label=model, color=c, alpha=0.95)
        plotted.append((tt, yy, c))
        series_for_ylim.append(yy)
        any_plotted = True

    # TODO: Uncomment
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
    # TODO: Uncomment this
    _set_ylabel_pretty(AXIS_LABELS["mean"], horizontal=horizontal_ylabel)
    # _set_ylabel_pretty(r"y_{t}", horizontal=horizontal_ylabel)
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
    robust_ylim: bool = False,
    robust_pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
    pin_outliers: bool = True,
    horizontal_ylabel: bool = True,
    # NEW: window / decimate
    t_start: Optional[float] = None,
    t_stop: Optional[float] = None,
    max_points: Optional[int] = 6000,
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

    tt, (ss,) = slice_time_window(t, s, t_start=t_start, t_stop=t_stop, max_points=max_points)

    plt.figure(figsize=DEFAULT_FIGSIZE_SINGLE)
    c = _get_model_color(model)
    plt.plot(tt, ss, color=c, alpha=0.95)

    if robust_ylim:
        lim = robust_ylim_from_series([ss], pct=robust_pct)
        if lim is not None:
            lo, hi = lim
            plt.ylim(lo, hi)
            if pin_outliers:
                annotate_outliers_pinned(tt, ss, lo, hi, color=c)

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

    xlab = METRIC_YLABELS["series__var_tot"] + (r" (dB)" if apply_db else "")
    ylab = METRIC_YLABELS["series__mse_pt"] + (r" (dB)" if apply_db else "")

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

    #TODO DELETE THIS
    # idx = [0, 2, 3]; models = [models[n] for n in idx]
    # models = []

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

    xlab = METRIC_YLABELS["series__var_tot"] + (r" (dB)" if apply_db else "")
    ylab = METRIC_YLABELS["series__mse_pt"] + (r" (dB)" if apply_db else "")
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
    robust_ylim: bool = False,
    robust_pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
    pin_outliers: bool = True,
    horizontal_ylabel: bool = True,
    # NEW: window / decimate
    t_start: Optional[float] = None,
    t_stop: Optional[float] = None,
    max_points: Optional[int] = 6000,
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
    truth_t = None
    for _, r in best_by_model.items():
        if truth_t is None and r.test.get("series__t", None) is not None:
            truth_t = np.asarray(r.test["series__t"])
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
                    tt, (yy,) = slice_time_window(
                        t, y, t_start=t_start, t_stop=t_stop, max_points=max_points
                    )

                    c = _get_model_color(model)
                    plt.figure(figsize=DEFAULT_FIGSIZE_SINGLE)

                    # plot truth (windowed)
                    if truth_t is not None and truth_y is not None:
                        Y = np.asarray(truth_y)
                        if Y.ndim == 3:
                            Y2 = Y[:, :, take_dy]
                        elif Y.ndim == 2:
                            Y2 = Y
                        else:
                            Y2 = None
                        if Y2 is not None and Y2.shape[1] == 1:
                            y_line = Y2[:, 0]
                            ttt, (yyy,) = slice_time_window(
                                truth_t, y_line, t_start=t_start, t_stop=t_stop, max_points=max_points
                            )
                            plt.plot(ttt, yyy, color="k", linestyle="--", linewidth=1.2, label="truth")

                    plt.plot(tt, yy, color=c, label=model, alpha=0.95)

                    if robust_ylim:
                        lim = robust_ylim_from_series([yy], pct=robust_pct)
                        if lim is not None:
                            lo, hi = lim
                            plt.ylim(lo, hi)
                            if pin_outliers:
                                annotate_outliers_pinned(tt, yy, lo, hi, color=c)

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
            t_start=t_start,
            t_stop=t_stop,
            max_points=max_points,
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
            t_start=t_start,
            t_stop=t_stop,
            max_points=max_points,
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
            t_start=t_start,
            t_stop=t_stop,
            max_points=max_points,
        )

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
    robust_ylim: bool = False,
    robust_pct: Tuple[float, float] = ROBUST_PCT_DEFAULT,
    pin_outliers: bool = True,
    horizontal_ylabel: bool = True,
    # NEW: window / decimate
    t_start: Optional[float] = None,
    t_stop: Optional[float] = None,
    max_points: Optional[int] = 6000,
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
            t_start=t_start,
            t_stop=t_stop,
            max_points=max_points,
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
        t_start=t_start,
        t_stop=t_stop,
        max_points=max_points,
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
        t_start=t_start,
        t_stop=t_stop,
        max_points=max_points,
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
        t_start=t_start,
        t_stop=t_stop,
        max_points=max_points,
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
        t_start=t_start,
        t_stop=t_stop,
        max_points=max_points,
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
        t_start=t_start,
        t_stop=t_stop,
        max_points=max_points,
    )

    # ---- overlay scatter (unchanged: it's pointwise; windowing is less meaningful here)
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

    # =========================
    # ROBUST / TEMPORAL METRICS (NEW)
    # =========================
    # We'll compute on the same time window [t_start, t_stop] for fairness.
    # For MSE/Var we apply dB if use_db=True (matches your paper plots).
    robust_rows: List[Dict[str, Any]] = []

    # ---- 1) Trimmed means (per model, per metric)
    mse_series = _collect_series_by_model(
        best_by_model, "series__mse_pt", take_dy=take_dy, reduce_mode="mean",
        apply_db=use_db, t_start=t_start, t_stop=t_stop
    )
    nll_series = _collect_series_by_model(
        best_by_model, "series__nll_pt", take_dy=take_dy, reduce_mode="mean",
        apply_db=False, t_start=t_start, t_stop=t_stop
    )
    var_series = _collect_series_by_model(
        best_by_model, "series__var_tot", take_dy=take_dy, reduce_mode="mean",
        apply_db=use_db, t_start=t_start, t_stop=t_stop
    )

    # ---- Rank-grid
    models_nll, R_nll = compute_rank_matrix(nll_series, ascending=True)
    plot_rank_grid(
        models=models_nll,
        R=R_nll,
        title="NLL Rank Grid",
        top_n=3,
        show_titles=False,
        save=save,
        out_dir=out_path,
        fname="rank_grid__nll__top3",
        figsize=(10, 3.2),
        dpi=FIG_DPI,
        key_left_pad=0.42,   # increase if you still want more left room
    )

    models_mse, R_mse = compute_rank_matrix(mse_series, ascending=True)
    plot_rank_grid(
        models=models_mse,
        R=R_mse,
        title="MSE Rank Grid",
        top_n=3,
        show_titles=False,
        save=save,
        out_dir=out_path,
        fname="rank_grid__mse__top3",
        figsize=(10, 3.2),
        dpi=FIG_DPI,
        key_left_pad=0.42,
    )


    # Global thresholds for time-at-risk (Option A: global percentile across all models)
    def _global_pct_thresh(series_dict: Dict[str, np.ndarray], pct: float) -> Optional[float]:
        vals = []
        for _, s in series_dict.items():
            ss = np.asarray(s).reshape(-1)
            ss = ss[np.isfinite(ss)]
            if ss.size:
                vals.append(ss)
        if not vals:
            return None
        allv = np.concatenate(vals, axis=0)
        return float(np.percentile(allv, pct))

    mse_tar_thresh = _global_pct_thresh(mse_series, TAR_GLOBAL_PCT)
    nll_tar_thresh = _global_pct_thresh(nll_series, TAR_GLOBAL_PCT)
    var_tar_thresh = _global_pct_thresh(var_series, TAR_GLOBAL_PCT)

    # ---- 2) Per-time ranking stats
    mse_rank = per_time_rank_stats(mse_series, ascending=True)  # lower MSE better
    nll_rank = per_time_rank_stats(nll_series, ascending=True)  # lower NLL better
    var_rank = per_time_rank_stats(var_series, ascending=True)  # lower total var isn't always "better" but still informative

    for model in _sorted_models(list(best_by_model.keys())):
        row: Dict[str, Any] = {"model": model, "seed": seed_dir.name}

        # trimmed mean
        if model in mse_series:
            row["mse_trim_mean"] = trimmed_mean(mse_series[model], trim_pct=TRIM_PCT_DEFAULT)
            row["mse_wins_mean"] = winsorized_mean(mse_series[model], winsor_pct=WINSORIZE_PCT_DEFAULT)
        if model in nll_series:
            row["nll_trim_mean"] = trimmed_mean(nll_series[model], trim_pct=TRIM_PCT_DEFAULT)
            row["nll_wins_mean"] = winsorized_mean(nll_series[model], winsor_pct=WINSORIZE_PCT_DEFAULT)
        if model in var_series:
            row["var_trim_mean"] = trimmed_mean(var_series[model], trim_pct=TRIM_PCT_DEFAULT)
            row["var_wins_mean"] = winsorized_mean(var_series[model], winsor_pct=WINSORIZE_PCT_DEFAULT)

        # time-at-risk (global percentile thresholds)
        if mse_tar_thresh is not None and model in mse_series:
            row["mse_time_at_risk"] = time_at_risk(mse_series[model], mse_tar_thresh)
            row["mse_tar_thresh"] = mse_tar_thresh
        if nll_tar_thresh is not None and model in nll_series:
            row["nll_time_at_risk"] = time_at_risk(nll_series[model], nll_tar_thresh)
            row["nll_tar_thresh"] = nll_tar_thresh
        if var_tar_thresh is not None and model in var_series:
            row["var_time_at_risk"] = time_at_risk(var_series[model], var_tar_thresh)
            row["var_tar_thresh"] = var_tar_thresh

        # rank stats
        if model in mse_rank:
            row["mse_pct_rank1"] = mse_rank[model]["pct_rank1"]
            row["mse_pct_rank2"] = mse_rank[model]["pct_rank2"]
            row["mse_mean_rank"] = mse_rank[model]["mean_rank"]
        if model in nll_rank:
            row["nll_pct_rank1"] = nll_rank[model]["pct_rank1"]
            row["nll_pct_rank2"] = nll_rank[model]["pct_rank2"]
            row["nll_mean_rank"] = nll_rank[model]["mean_rank"]
        if model in var_rank:
            row["var_pct_rank1"] = var_rank[model]["pct_rank1"]
            row["var_pct_rank2"] = var_rank[model]["pct_rank2"]
            row["var_mean_rank"] = var_rank[model]["mean_rank"]

        robust_rows.append(row)

    # Print a compact view (sorted by nll_pct_rank2 desc, then nll_trim_mean asc if present)
    def _sort_key(d: Dict[str, Any]) -> Tuple[float, float]:
        r2 = d.get("nll_pct_rank2", None)
        tm = d.get("nll_trim_mean", None)
        r2v = float(r2) if isinstance(r2, (float, int, np.floating)) and np.isfinite(r2) else -1e9
        tmv = float(tm) if isinstance(tm, (float, int, np.floating)) and np.isfinite(tm) else 1e9
        return (-r2v, tmv)

    robust_rows_sorted = sorted(robust_rows, key=_sort_key)
    print("\n=== Robust/Temporal metrics (sorted by NLL %rank<=2 desc, then trimmed NLL asc) ===")
    for d in robust_rows_sorted:
        print(
            f"{d['model']:>14s} | "
            f"nll_trim={fmt_scalar(d.get('nll_trim_mean')):>8s} | "
            f"nll_tar={fmt_scalar(d.get('nll_time_at_risk')):>8s} | "
            f"nll_%r1={fmt_scalar(d.get('nll_pct_rank1')):>8s} | "
            f"nll_%r2={fmt_scalar(d.get('nll_pct_rank2')):>8s} | "
            f"mse_trim={fmt_scalar(d.get('mse_trim_mean')):>8s} | "
            f"mse_tar={fmt_scalar(d.get('mse_time_at_risk')):>8s}"
        )

    if save and out_path is not None:
        save_robust_metrics_table(robust_rows_sorted, out_path, name="robust_temporal_metrics")

    # ---- Robust metric bar plots (NEW, optional but very helpful)
    plot_metric_bars_from_rows(
        robust_rows_sorted,
        key="nll_pct_rank2",
        title=f"{seed_dir.name}: % time rank≤2 (NLL_point)",
        sort_desc=True,
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="bars__nll_pct_rank2",
    )
    plot_metric_bars_from_rows(
        robust_rows_sorted,
        key="nll_time_at_risk",
        title=f"{seed_dir.name}: time-at-risk (NLL_point) (lower is better)",
        sort_desc=False,  # lower better
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="bars__nll_time_at_risk",
    )

    # ---- 3) Calibration-conditioned error curves (E[MSE | var-bin]) (NEW plot)
    plot_calibration_conditioned_error(
        best_by_model,
        title=f"{seed_dir.name}: Calibration-conditioned error (E[MSE | var])",
        metric_pair=("series__mse_pt", "series__var_tot"),
        take_dy=take_dy,
        apply_db=use_db,
        models_subset=None,   # or ["LT-Structured","VRNN","DSSM"]
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="calib__mse_given_var",
        horizontal_ylabel=horizontal_ylabel,
    )

    # ---- PIT histograms (NEW)
    plot_pit_histograms(
        best_by_model,
        title=f"{seed_dir.name}: PIT histograms (calibration)",
        take_dy=take_dy,
        models_subset=None,  # or ["LT-Structured","VRNN","DSSM"]
        num_bins=25,
        show_titles=show_titles,
        save=save,
        out_dir=out_path,
        fname="calib__pit_hist",
    )

    # --- Representative seed temporal table (for main Figure 4) ---
    rep_rows, rep_txt = make_rep_seed_temporal_table(
        best_by_model,
        seed_name=seed_dir.name,
        take_dy=take_dy,
        use_db_for_mse_var=use_db,   # matches your MSE/Var plots
        t_start=t_start,
        t_stop=t_stop,
        trim_pct=TRIM_PCT_DEFAULT,
        winsor_pct=WINSORIZE_PCT_DEFAULT,
    )
    print(rep_txt)

    # Save next to other plots/tables in the same seed output folder
    save_rep_seed_temporal_table(rep_rows, out_dir=out_path, seed_name=seed_dir.name)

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
            t_start=t_start,
            t_stop=t_stop,
            max_points=max_points,
        )    

# =========================
# CLI / RUN
# =========================
if __name__ == "__main__":
    # -----------------------------
    # USER CONFIG (edit these)
    # -----------------------------
    run = "jena_climate_opt"
    structured = True

    if structured:
        if run == "jena_climate_opt":
            seed_dir = r"results\jena_climate_opt\seed_2300"
        elif run == "jena_climate_no_opt":
            seed_dir = r"results\jena_climate_no_opt\seed_700"
        elif run == "synthetic_e1_opt":
            seed_dir = r"results\synthetic_e1_opt\seed_1600"
        elif run == "synthetic_e1_no_opt":
            seed_dir = r"results\synthetic_e1_no_opt\seed_1100"
        else:
            raise ValueError(f"Unknown run='{run}'")
    else:
        seed_dir = r"results\jena_climate_opt\seed_300"

    save = True
    out_dir = None              # or r"...\_figs"
    use_db = True              # dB scale for MSE / variance
    take_dy = 0
    pick_model = None           # e.g. "LT-Structured"
    primary_pick_metric = "nll_set"
    max_reasonable = 1e6

    make_all_single_models = True
    show_titles = False

    # -----------------------------
    # ROBUST VISUALIZATION CONTROLS
    # -----------------------------
    robust_ylim = False
    robust_pct = (0.0, 99.5)    # percentile clipping (change bottom bound to 0.5 for dB)
    pin_outliers = True        # annotate clipped points
    horizontal_ylabel = True    # paper-style y-labels

    # -----------------------------
    # TIME WINDOW (Paper Fig 2/3)
    # -----------------------------
    t_start = 3000
    t_stop = 11000
    max_points = 6000           # decimate inside the window for nicer lines

    t_start = None
    t_stop = None
    max_points = 50_000           # decimate inside the window for nicer lines

    t_start = 8150
    t_stop = 8250
    max_points = 50_000           # decimate inside the window for nicer lines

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
        t_start=t_start,
        t_stop=t_stop,
        max_points=max_points,
    )
