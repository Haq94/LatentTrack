# utils/gen_figs.py 
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List

import numpy as np

# --- MUST be set before importing pyplot (prevents Qt/debugpy backend issues) ---
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl
mpl.use("Agg", force=True)

import matplotlib.pyplot as plt

from utils.save_fig import set_paper_style, save_fig, icml_figsize, MODEL_COLORS


# ============================================================
# Loss Curve Diagnostic
# ============================================================

def save_update_loss_curve(
    save_folder: Path,
    trace: Dict[str, List[float]],
    *,
    fname_stem: str = "loss_curve",
    title: str = "Training diagnostics (per update)",
) -> None:
    """
    Saves:
      - <fname_stem>.npz  (arrays)
      - <fname_stem>.png  (plot)
      - <fname_stem>.pdf  (plot)

    Expected keys in `trace` (lists of floats, all same length ideally):
      - "loss"  (optional but recommended)
      - "nll"   (optional)
      - "kl"    (optional)
      - "elbo"  (optional)
      - "step"  (optional) custom x-axis
    """
    save_folder = Path(save_folder)
    save_folder.mkdir(parents=True, exist_ok=True)

    # ---- coerce to numpy (1D float arrays) ----
    out_np: Dict[str, np.ndarray] = {}
    for k, v in (trace or {}).items():
        if v is None:
            continue
        arr = np.asarray(v, dtype=np.float32).reshape(-1)
        out_np[k] = arr

    # Always save the raw arrays (even if empty)
    npz_path = save_folder / f"{fname_stem}.npz"
    np.savez_compressed(npz_path, **out_np)

    # ---- decide which series to plot ----
    series_keys = ["loss", "nll", "kl", "elbo"]
    present = [k for k in series_keys if k in out_np and out_np[k].size > 0]

    # Nothing to plot -> just return after saving npz
    if len(present) == 0:
        print(f"[diag] saved {npz_path.name} (no non-empty series to plot) in {save_folder}")
        return

    # ---- choose x-axis length robustly ----
    if "step" in out_np and out_np["step"].size > 0:
        x = out_np["step"].astype(np.int64).reshape(-1)
        xlab = "update_step"
    else:
        # infer length from the first available series (not from loss!)
        L = int(out_np[present[0]].size)
        x = np.arange(L, dtype=np.int64)
        xlab = "update_idx"

    # ---- make all plotted series the same length to avoid crashes ----
    lengths = [x.size] + [out_np[k].size for k in present]
    Lmin = int(min(lengths))
    if Lmin <= 0:
        print(f"[diag] saved {npz_path.name} (empty after alignment) in {save_folder}")
        return

    x = x[:Lmin]
    for k in present:
        out_np[k] = out_np[k][:Lmin]

    # ---- plot ----
    plt.figure(figsize=(7.0, 4.0))
    for k in present:
        plt.plot(x, out_np[k], label=k)

    plt.xlabel(xlab)
    plt.ylabel("value")
    plt.title(title)
    plt.legend()
    plt.tight_layout()

    png_path = save_folder / f"{fname_stem}.png"
    pdf_path = save_folder / f"{fname_stem}.pdf"
    plt.savefig(png_path, dpi=200)
    plt.savefig(pdf_path)
    plt.close()

    print(f"[diag] saved {npz_path.name}, {png_path.name}, {pdf_path.name} in {save_folder}")



# ============================================================
# Figure 1
# ============================================================

def fig1_latenttrack_loop_schematic(
    *,
    width: str = "double",
) -> plt.Figure:
    """
    Figure 1 (paper): "LatentTrack predict–generate–update loop (supervised case).
    Prior over z_t; hypernetwork g_eta generates theta_t; mixture predictive
    p_{theta}(y_t | x_t; theta_t); amortized update to q_psi(z_t | D_{1:t})."

    This draws a clean diagram programmatically (no external assets).
    """
    set_paper_style()
    fig = plt.figure(figsize=icml_figsize(width, aspect=0.45))
    ax = fig.add_subplot(111)
    ax.axis("off")

    # helper drawing
    def box(x, y, w, h, text, fc="#ffffff"):
        rect = plt.Rectangle((x, y), w, h, facecolor=fc, edgecolor="black", linewidth=1.2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=11)

    def arrow(x1, y1, x2, y2, text=None):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(arrowstyle="->", linewidth=1.6),
        )
        if text is not None:
            ax.text((x1+x2)/2, (y1+y2)/2 + 0.03, text, ha="center", va="bottom", fontsize=10)

    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)

    # Nodes
    box(0.07, 0.55, 0.20, 0.22, r"Prior/Transition" "\n" r"$p_\phi(z_t \mid z_{t-1}, D_{1:t-1})$")
    box(0.33, 0.55, 0.16, 0.22, r"Latent state" "\n" r"$z_t$")
    box(0.55, 0.55, 0.18, 0.22, r"Hypernetwork" "\n" r"$g_\eta(z_t)\rightarrow \theta_t$")
    box(0.78, 0.55, 0.18, 0.22, r"Predictive" "\n" r"$p_{\theta_t}(y_t\mid x_t)$")

    box(0.33, 0.18, 0.30, 0.22, r"Update (amortized)" "\n" r"$q_\psi(z_t\mid D_{1:t})$" "\n" r"(via encoder+summarizer)")
    box(0.07, 0.18, 0.20, 0.22, r"Data" "\n" r"$D_t=(x_t,y_t)$")

    # Arrows
    arrow(0.27, 0.66, 0.33, 0.66, r"predict")
    arrow(0.49, 0.66, 0.55, 0.66, r"generate")
    arrow(0.73, 0.66, 0.78, 0.66)

    arrow(0.17, 0.40, 0.33, 0.29, r"observe")
    arrow(0.88, 0.55, 0.63, 0.29, r"loss/ELBO")
    arrow(0.48, 0.40, 0.48, 0.55, r"filter")

    ax.text(0.5, 0.93, "LatentTrack Predict–Generate–Update Loop", ha="center", va="center", fontsize=13)
    return fig


# ============================================================
# Figure 2
# ============================================================

def fig2_latency_nll_pareto(
    points: Dict[str, Tuple[float, float]],
    *,
    width: str = "single",
    show_pareto: bool = True,
) -> plt.Figure:
    """
    Figure 2 (paper): "Latency–NLL Pareto frontier under matched parameter counts
    and predictive samples. Lower-left is better."

    Inputs:
      points: dict[model_name] = (latency_ms, nll)
    """
    set_paper_style()
    fig = plt.figure(figsize=icml_figsize(width, aspect=0.8))
    ax = fig.add_subplot(111)

    xs, ys, labels = [], [], []
    for name, (lat_ms, nll) in points.items():
        xs.append(lat_ms)
        ys.append(nll)
        labels.append(name)

        c = MODEL_COLORS.get(name, "#333333")
        ax.scatter([lat_ms], [nll], s=60, color=c, edgecolor="black", linewidth=0.6, zorder=3)
        ax.text(lat_ms, nll, f"  {name}", va="center", fontsize=10)

    ax.set_xlabel("Latency (ms / step)")
    ax.set_ylabel("NLL (lower is better)")
    ax.set_title("Latency–NLL Tradeoff (Pareto)")

    if show_pareto and len(xs) >= 2:
        # Pareto frontier: minimize both latency and nll
        pts = sorted(zip(xs, ys), key=lambda t: (t[0], t[1]))
        frontier = []
        best_y = float("inf")
        for x, y in pts:
            if y <= best_y:
                frontier.append((x, y))
                best_y = y
        fx, fy = zip(*frontier)
        ax.plot(fx, fy, linestyle="--", linewidth=2.0, color="black", alpha=0.8, zorder=2)

    ax.grid(True)
    return fig


# ============================================================
# Figure 3
# ============================================================

def fig3_calibration_mse_vs_var_ood(
    mse: np.ndarray,
    var: np.ndarray,
    *,
    model_name: str = "LatentTrack",
    width: str = "single",
    max_points: int = 5000,
) -> plt.Figure:
    """
    Figure 3 (paper): "Calibration: MSE vs predicted variance on OOD (scatter)
    with slope and R^2. LatentTrack targets stronger correlation and reduced
    overconfidence."

    Inputs:
      mse: per-point squared error array (N,)
      var: per-point predictive variance array (N,)
    """
    set_paper_style()
    fig = plt.figure(figsize=icml_figsize(width, aspect=0.85))
    ax = fig.add_subplot(111)

    mse = np.asarray(mse).reshape(-1)
    var = np.asarray(var).reshape(-1)

    # subsample for readability
    n = len(mse)
    if n == 0:
        raise ValueError("Empty mse array.")
    if n > max_points:
        idx = np.random.default_rng(0).choice(n, size=max_points, replace=False)
        mse_s = mse[idx]
        var_s = var[idx]
    else:
        mse_s = mse
        var_s = var

    c = MODEL_COLORS.get(model_name, "#1f77b4")
    ax.scatter(var_s, mse_s, s=18, color=c, alpha=0.55, edgecolor="none")

    # Fit line: mse ≈ a * var + b
    X = var_s
    Y = mse_s
    a, b = np.polyfit(X, Y, deg=1)
    Yhat = a * X + b

    # R^2
    ss_res = float(np.sum((Y - Yhat) ** 2))
    ss_tot = float(np.sum((Y - np.mean(Y)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)

    xx = np.linspace(float(np.min(X)), float(np.max(X)), 200)
    yy = a * xx + b
    ax.plot(xx, yy, color="black", linewidth=2.0, linestyle="--")

    ax.set_xlabel("Predicted variance")
    ax.set_ylabel("Squared error (MSE per point)")
    ax.set_title(f"Calibration (OOD): MSE vs Variance — {model_name}")
    ax.text(
        0.02,
        0.98,
        f"slope={a:.3f}\n$R^2$={r2:.3f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.9, edgecolor="black"),
    )

    return fig


# ============================================================
# Figure 4
# ============================================================

def fig4_ablations_nll_vs_K_and_d(
    K_vals: Sequence[float],
    nll_vs_K: Sequence[float],
    d_vals: Sequence[float],
    nll_vs_d: Sequence[float],
    *,
    width: str = "double",
) -> plt.Figure:
    """
    Figure 4 (paper): "Ablations: (Left) NLL vs mixture samples K; (Right)
    NLL vs latent dimension d."

    Inputs:
      K_vals, nll_vs_K: x/y for left plot
      d_vals, nll_vs_d: x/y for right plot
    """
    set_paper_style()
    fig = plt.figure(figsize=icml_figsize(width, aspect=0.42))

    ax1 = fig.add_subplot(1, 2, 1)
    ax2 = fig.add_subplot(1, 2, 2)

    ax1.plot(K_vals, nll_vs_K, marker="o", color=MODEL_COLORS["LatentTrack"])
    ax1.set_xlabel("Mixture samples K")
    ax1.set_ylabel("NLL")
    ax1.set_title("Ablation: NLL vs K")

    ax2.plot(d_vals, nll_vs_d, marker="o", color=MODEL_COLORS["LatentTrack"])
    ax2.set_xlabel("Latent dimension d")
    ax2.set_ylabel("NLL")
    ax2.set_title("Ablation: NLL vs d")

    return fig


# ============================================================
# Convenience: save all figures example
# ============================================================

def example_write_figs(out_dir: Union[str, Path] = "paper/figs") -> None:
    """
    Example driver (you can delete). Shows how to generate and save.
    """
    out_dir = Path(out_dir)

    # Fig 1
    fig = fig1_latenttrack_loop_schematic(width="double")
    save_fig(fig, out_dir / "fig1_latenttrack_loop.pdf")
    plt.close(fig)

    # Fig 2 example
    points = {
        "LatentTrack": (1.3, 0.92),
        "VRNN": (2.2, 1.10),
        "MC-Dropout": (1.1, 1.18),
        "Deep Ensembles": (3.6, 0.98),
        "BBB": (2.8, 1.05),
    }
    fig = fig2_latency_nll_pareto(points, width="single")
    save_fig(fig, out_dir / "fig2_latency_nll_pareto.pdf")
    plt.close(fig)

    # Fig 3 example
    rng = np.random.default_rng(0)
    var = rng.lognormal(mean=-2.0, sigma=0.7, size=4000)
    mse = 0.9 * var + 0.02 + rng.normal(0.0, 0.02, size=4000)
    mse = np.clip(mse, 0.0, None)
    fig = fig3_calibration_mse_vs_var_ood(mse=mse, var=var, model_name="LatentTrack", width="single")
    save_fig(fig, out_dir / "fig3_calibration_mse_vs_var.pdf")
    plt.close(fig)

    # Fig 4 example
    K_vals = [1, 2, 4, 8, 16]
    nll_vs_K = [1.22, 1.15, 1.08, 1.03, 1.01]
    d_vals = [4, 8, 16, 32, 64]
    nll_vs_d = [1.10, 1.05, 1.02, 1.01, 1.03]
    fig = fig4_ablations_nll_vs_K_and_d(K_vals, nll_vs_K, d_vals, nll_vs_d, width="double")
    save_fig(fig, out_dir / "fig4_ablations.pdf")
    plt.close(fig)


if __name__ == "__main__":
    example_write_figs()
