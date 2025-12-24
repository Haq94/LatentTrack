from __future__ import annotations

import os
# --- MUST be set before importing pyplot (prevents Qt/debugpy backend issues) ---
os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib as mpl
mpl.use("Agg", force=True)

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Optional, Tuple, Dict



# --- Consistent model color scheme (use everywhere) ---
MODEL_COLORS: Dict[str, str] = {
    "LatentTrack": "#1f77b4",      # blue
    "VRNN": "#ff7f0e",             # orange
    "MC-Dropout": "#2ca02c",       # green
    "Deep Ensembles": "#d62728",   # red
    "BBB": "#9467bd",              # purple
    "TTT": "#8c564b",              # brown
    "MLP": "#7f7f7f",              # gray (if you ever plot it)
}


def set_paper_style(
    *,
    font_size: int = 11,
    axes_label_size: int = 12,
    title_size: int = 12,
    legend_size: int = 10,
    tick_size: int = 10,
    line_width: float = 2.0,
    marker_size: float = 6.0,
) -> None:
    """
    Global matplotlib rcParams for paper-quality figures (ICML-ish).
    """
    mpl.rcParams.update({
        "figure.dpi": 150,
        "savefig.dpi": 300,

        "font.size": font_size,
        "axes.labelsize": axes_label_size,
        "axes.titlesize": title_size,
        "legend.fontsize": legend_size,
        "xtick.labelsize": tick_size,
        "ytick.labelsize": tick_size,

        "axes.linewidth": 1.2,
        "grid.linewidth": 0.8,
        "lines.linewidth": line_width,
        "lines.markersize": marker_size,

        "axes.grid": True,
        "grid.alpha": 0.25,
        "grid.linestyle": "-",

        "legend.frameon": True,
        "legend.framealpha": 0.95,
        "legend.fancybox": True,

        "pdf.fonttype": 42,  # embed fonts
        "ps.fonttype": 42,
    })


def icml_figsize(
    width: str = "single",
    *,
    aspect: float = 0.62,
) -> Tuple[float, float]:
    """
    Reasonable ICML-like sizes in inches.
      - single: ~3.25 in
      - double: ~6.75 in
    """
    if width == "single":
        w = 3.25
    elif width == "double":
        w = 6.75
    else:
        raise ValueError("width must be 'single' or 'double'")
    h = w * aspect
    return (w, h)


def save_fig(
    fig: plt.Figure,
    out_path: Union[str, Path],
    *,
    tight: bool = True,
    pad: float = 0.02,
) -> Path:
    """
    Save a figure as PDF with consistent settings.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    kwargs = {}
    if tight:
        kwargs["bbox_inches"] = "tight"
        kwargs["pad_inches"] = pad

    fig.savefig(str(out_path), format="pdf", **kwargs)
    return out_path
