# utils/synthetic_e1_fixed_grid_figs.py
from __future__ import annotations

import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import matplotlib.pyplot as plt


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


plt.rcParams.update(
    {
        "figure.dpi": FIG_DPI,
        "axes.titlesize": TITLE_FONTSIZE,
        "axes.labelsize": LABEL_FONTSIZE,
        "xtick.labelsize": TICK_FONTSIZE,
        "ytick.labelsize": TICK_FONTSIZE,
        "legend.fontsize": LEGEND_FONTSIZE,
        "lines.linewidth": LINEWIDTH,
    }
)

# -------------------------
# Ground-truth: SyntheticE1
# -------------------------
try:
    from data.synthetic_e1 import SyntheticE1
except Exception:
    from synthetic_e1 import SyntheticE1  # type: ignore


# -------------------------
# Data containers
# -------------------------
@dataclass
class ProbeOut:
    x_probe: np.ndarray           # (G,1)

    mu_true: np.ndarray           # (T,G,1)
    sig_true: np.ndarray          # (T,G,1)   (std)
    y_probe: np.ndarray           # (T,G,1) sampled from truth at probe points

    mu_samps: np.ndarray          # (T,K,G,1)
    var_samps: np.ndarray         # (T,K,G,1)  aleatoric VAR samples (already exp(logvar))

    mu_hat: np.ndarray            # (T,G,1)
    var_epi: np.ndarray           # (T,G,1)
    var_ale: np.ndarray           # (T,G,1)
    var_tot: np.ndarray           # (T,G,1)

    nll_pt: np.ndarray            # (T,G)
    mse_pt: np.ndarray            # (T,G)


# -------------------------
# Utils
# -------------------------
def _ensure_dir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _savefig_both(path_no_ext: Path) -> None:
    """
    Save current figure as both PNG and PDF.
    Pass a path WITHOUT extension (we append .png / .pdf).
    """
    plt.savefig(path_no_ext.with_suffix(".png"), dpi=FIG_DPI, bbox_inches="tight")
    plt.savefig(path_no_ext.with_suffix(".pdf"), bbox_inches="tight")


def _to_torch(x: np.ndarray, device: torch.device, double: bool) -> torch.Tensor:
    t = torch.as_tensor(np.asarray(x), device=device)
    return t.double() if double else t.float()


def _moving_average(x: np.ndarray, win: int) -> np.ndarray:
    if win is None or win <= 1:
        return np.asarray(x)
    k = np.ones(win, dtype=np.float32) / float(win)
    return np.convolve(np.asarray(x), k, mode="valid")


def _smooth_with_t(y: np.ndarray, smooth_win: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (t_axis, y_smoothed) aligned to ORIGINAL t.
      - if smooth_win <= 1: t = 1..T
      - else (valid conv):  t = smooth_win..T
    """
    y = np.asarray(y)
    ys = _moving_average(y, smooth_win)
    if smooth_win is None or smooth_win <= 1:
        tt = np.arange(1, 1 + len(ys))
    else:
        # valid conv => length = T - smooth_win + 1, corresponds to t = smooth_win..T
        tt = np.arange(smooth_win, smooth_win + len(ys))
    return tt, ys


def _ensure_bn1(x: torch.Tensor) -> torch.Tensor:
    """
    Ensure tensor is shaped (1,N,1).
    Accepts: (N,), (N,1), (1,N,1)
    """
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim == 2:
        x = x[None, ...]
    if x.ndim != 3:
        raise ValueError(f"Expected (N,1) or (1,N,1), got {tuple(x.shape)}")
    return x


def _gaussian_nll(y: torch.Tensor, mu: torch.Tensor, var: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    """
    y, mu, var: (..., Dy)
    returns: (...,) summed over Dy
    """
    var = torch.clamp(var, min=eps)
    return 0.5 * (torch.log(2 * torch.pi * var) + (y - mu) ** 2 / var).sum(dim=-1)


def _mixture_nll(y: torch.Tensor, mu_k: torch.Tensor, var_k: torch.Tensor) -> torch.Tensor:
    """
    log p(y) ≈ log( (1/K) Σ_k N(y; mu_k, var_k) )
    y: (G,1)  mu_k/var_k: (K,G,1)
    returns: (G,)
    """
    K = int(mu_k.shape[0])
    nll_k = _gaussian_nll(y[None, ...], mu_k, var_k)  # (K,G)
    logp_k = -nll_k
    logp = torch.logsumexp(logp_k, dim=0) - float(np.log(K))
    return -logp


# -------------------------
# Region labeling (A,B,C,A')
# -------------------------
def _get_regime_segments(synth_truth: SyntheticE1, T: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
      change_points: array of boundaries (including 1 and T+1)
      labels: array of regime labels for each segment
      centers: array of segment centers (in t) for text placement
    """
    # robustly query synth._regime(t)
    regs = []
    for t in range(1, T + 1):
        r = synth_truth._regime(t)  # type: ignore[attr-defined]
        regs.append(str(r))

    change = [1]
    labels = []
    start = 1
    cur = regs[0]
    for idx, r in enumerate(regs, start=1):
        if r != cur:
            # segment start..idx-1
            labels.append(cur)
            change.append(idx)
            cur = r
            start = idx
    labels.append(cur)
    change.append(T + 1)

    change_points = np.asarray(change, dtype=int)
    labels_arr = np.asarray(labels, dtype=object)

    centers = []
    for s, e in zip(change_points[:-1], change_points[1:]):
        centers.append(0.5 * (s + (e - 1)))
    centers = np.asarray(centers, dtype=float)

    return change_points, labels_arr, centers


def _annotate_regimes(ax: plt.Axes, synth_truth: SyntheticE1, T: int) -> None:
    """
    Add subtle background shading + vertical boundaries + text labels for regimes.
    """
    cps, labels, centers = _get_regime_segments(synth_truth, T)

    # subtle alternating shading
    for i, (s, e, lab, cen) in enumerate(zip(cps[:-1], cps[1:], labels, centers)):
        if i % 2 == 0:
            ax.axvspan(s, e - 1, alpha=0.06, color="black", lw=0)
        # label near top of axes
        ax.text(
            cen,
            0.98,
            str(lab),
            transform=ax.get_xaxis_transform(),
            ha="center",
            va="top",
            fontsize=9,
            alpha=0.9,
        )

    # boundaries (excluding start/end)
    for b in cps[1:-1]:
        ax.axvline(b, color="black", alpha=0.15, linewidth=1.0)


# -------------------------
# Model loader
# -------------------------
def load_json(p: Path) -> Dict[str, Any]:
    with p.open("r") as f:
        return json.load(f)


def load_model_from_run_dir(model_run_dir: Path, device: torch.device, double: bool) -> Tuple[torch.nn.Module, Dict[str, Any]]:
    cfg_path = model_run_dir / "run_cfg.json"
    ckpt_path = model_run_dir / "model.pt"
    if not cfg_path.exists():
        raise FileNotFoundError(f"Missing: {cfg_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Missing: {ckpt_path}")

    cfg = load_json(cfg_path)

    try:
        from utils.model_builders import build_model_from_cfg
    except Exception:
        from model_builders import build_model_from_cfg  # type: ignore

    model = build_model_from_cfg(cfg)
    ckpt = torch.load(str(ckpt_path), map_location="cpu")

    state = None
    if isinstance(ckpt, dict) and "state_dict" in ckpt:
        state = ckpt["state_dict"]
    elif isinstance(ckpt, dict):
        state = ckpt
    elif isinstance(ckpt, torch.nn.Module):
        model = ckpt
    else:
        raise ValueError(f"Unrecognized checkpoint format: {ckpt_path}")

    if state is not None:
        model.load_state_dict(state, strict=False)

    model = model.to(device)
    model = model.double() if double else model.float()
    model.eval()
    return model, cfg


# -------------------------
# Truth mu(x,t), sigma(x,t)
# -------------------------
def synth_params_from_cfg(cfg: Dict[str, Any]) -> Dict[str, Any]:
    p = dict(T=12000, sigma0=0.05, sigma1=0.15, a=2.0, sigma2=0.08, seed=0, N_t=8)

    for key in ("T", "T_total", "T_test", "T_train"):
        if key in cfg:
            p["T"] = int(cfg[key])
            break
    for key in ("N_t", "Nt", "num_points", "points_per_t"):
        if key in cfg:
            p["N_t"] = int(cfg[key])
            break

    for k in ("sigma0", "sigma_0"):
        if k in cfg:
            p["sigma0"] = float(cfg[k])
    for k in ("sigma1", "sigma_1"):
        if k in cfg:
            p["sigma1"] = float(cfg[k])
    for k in ("sigma2", "sigma_2"):
        if k in cfg:
            p["sigma2"] = float(cfg[k])
    if "a" in cfg:
        p["a"] = float(cfg["a"])
    if "seed" in cfg:
        p["seed"] = int(cfg["seed"])
    return p


@torch.no_grad()
def true_mu_sigma(
    *,
    synth: SyntheticE1,
    t: int,
    x_probe: np.ndarray,
    device: torch.device,
    double: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
      mu_true: (G,1)
      sig_true:(G,1)  std
    """
    x = _to_torch(x_probe, device=device, double=double)
    if x.ndim == 1:
        x = x[:, None]

    reg = synth._regime(t)   # type: ignore[attr-defined]
    alpha = synth._alpha(t)  # type: ignore[attr-defined]

    if reg == "A":
        mu = (1 - alpha) * synth._fA(x) + alpha * synth._gA(x)  # type: ignore[attr-defined]
    elif reg == "B":
        mu = (1 - alpha) * synth._fB(x) + alpha * synth._gB(x)  # type: ignore[attr-defined]
    elif reg == "C":
        mu = (1 - alpha) * synth._fC(x, t) + alpha * synth._gC(x, t)  # type: ignore[attr-defined]
    else:  # A'
        mu = synth._gA(x)  # type: ignore[attr-defined]

    mu = mu + synth._b(t)  # type: ignore[attr-defined]

    sig = (
        synth.sigma0
        + synth.sigma1 * torch.sigmoid(synth.a * x)
        + synth.sigma2 * synth._h(t)  # type: ignore[attr-defined]
    )

    mu_np = mu.detach().cpu().numpy()
    sig_np = sig.detach().cpu().numpy()
    if mu_np.ndim == 1:
        mu_np = mu_np[:, None]
    if sig_np.ndim == 1:
        sig_np = sig_np[:, None]
    return mu_np, sig_np


def _clone_synth_with_seed(synth: SyntheticE1, seed: int) -> SyntheticE1:
    kwargs = dict(
        T=int(getattr(synth, "T", 12000)),
        N_t=int(getattr(synth, "N_t", 8)),
        seed=int(seed),
        sigma0=float(getattr(synth, "sigma0", 0.05)),
        sigma1=float(getattr(synth, "sigma1", 0.15)),
        a=float(getattr(synth, "a", 2.0)),
        sigma2=float(getattr(synth, "sigma2", 0.08)),
    )
    return SyntheticE1(**kwargs)


# -------------------------
# Model adapter (predict returns LOGVAR -> convert to VAR here)
# -------------------------
class ModelAdapter:
    def __init__(self, model: torch.nn.Module, cfg: Dict[str, Any], model_key: str):
        self.model = model
        self.cfg = cfg
        self.model_key = model_key

    def init_state(self, device: torch.device, double: bool) -> Any:
        if hasattr(self.model, "init_state"):
            return self.model.init_state(batch_size=1, device=device, double=double)
        return None

    @torch.no_grad()
    def predict(self, h: Any, x_b: torch.Tensor, K: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x_b: (1,G,1)
        Returns:
          mu_k:  (K,G,1)
          var_k: (K,G,1)   variance (exp(logvar) + clamp)
        """
        if hasattr(self.model, "predict"):
            fn = self.model.predict

            # call attempts to tolerate signature differences
            call_attempts = [
                lambda: fn(h, x_b, K),
                lambda: fn(h, x_b, K=K),
                lambda: fn(h, x_b, k=K),
                lambda: fn(x_b, K),
                lambda: fn(x_b, K=K),
                lambda: fn(x_b, k=K),
            ]

            out = None
            last_err: Optional[Exception] = None
            for attempt in call_attempts:
                try:
                    out = attempt()
                    break
                except TypeError as e:
                    last_err = e
            if out is None:
                raise TypeError(f"{self.model_key}.predict() signature mismatch. Last error: {last_err}")

            # unpack (second output is LOGVAR)
            if isinstance(out, dict):
                if "mu_samps" in out:
                    mu = out["mu_samps"]
                elif "mu_k" in out:
                    mu = out["mu_k"]
                else:
                    raise ValueError(f"{self.model_key}.predict() dict missing mu keys: {list(out.keys())}")

                if "logvar_samps" in out:
                    logvar = out["logvar_samps"]
                elif "logvar_k" in out:
                    logvar = out["logvar_k"]
                elif "var_samps" in out:
                    logvar = out["var_samps"]   # treat as logvar
                elif "var_k" in out:
                    logvar = out["var_k"]       # treat as logvar
                else:
                    raise ValueError(f"{self.model_key}.predict() dict missing logvar keys: {list(out.keys())}")

            elif isinstance(out, (tuple, list)) and len(out) >= 2:
                mu, logvar = out[0], out[1]
            else:
                raise ValueError(f"{self.model_key}.predict() returned unrecognized type: {type(out)}")

            # shapes: (K,B,G,1) or (K,G,1)
            if mu.ndim == 4:
                mu = mu[:, 0]
            if logvar.ndim == 4:
                logvar = logvar[:, 0]

            var = torch.exp(logvar)
            var = torch.clamp(var, min=1e-8, max=1e8)
            return mu, var

        # Stateless fallback: repeated forward calls
        x = x_b[0]  # (G,1)
        mu_list, var_list = [], []
        for _ in range(int(K)):
            y = self.model(x)
            if isinstance(y, (tuple, list)) and len(y) == 2:
                mu, logvar = y
                var = torch.exp(logvar)
            elif torch.is_tensor(y) and y.shape[-1] == 2:
                mu = y[..., :1]
                var = torch.exp(y[..., 1:2])
            else:
                mu = y if torch.is_tensor(y) else torch.as_tensor(y, device=x.device)
                var = torch.zeros_like(mu) + 1e-4
            var = torch.clamp(var, min=1e-8, max=1e8)
            mu_list.append(mu)
            var_list.append(var)
        return torch.stack(mu_list, dim=0), torch.stack(var_list, dim=0)

    @torch.no_grad()
    def update_state(self, h: Any, X_obs: torch.Tensor, Y_obs: torch.Tensor, double: bool = False) -> Any:
        """
        Robust update:
          - if model has update_state: use it
          - else if model has update / filter_step / elbo_step: use best available
          - else: no-op (return h)
        """
        X_obs = _ensure_bn1(X_obs)
        Y_obs = _ensure_bn1(Y_obs)

        # Most common in your stateful models
        if hasattr(self.model, "update_state"):
            try:
                return self.model.update_state(h, X_obs, Y_obs, double=double)
            except TypeError:
                return self.model.update_state(h, X_obs, Y_obs)

        # Some models may expose update(h, X, Y) or update(X, Y)
        if hasattr(self.model, "update"):
            try:
                return self.model.update(h, X_obs, Y_obs)
            except TypeError:
                return self.model.update(X_obs, Y_obs)

        if hasattr(self.model, "filter_step"):
            try:
                return self.model.filter_step(h, X_obs, Y_obs)
            except TypeError:
                return self.model.filter_step(X_obs, Y_obs)

        # Last resort: use elbo_step as a "filtering update" with beta=0
        if hasattr(self.model, "elbo_step"):
            try:
                _, _, h_new = self.model.elbo_step(h, X_obs, Y_obs, beta=0.0, K=1)
                return h_new
            except TypeError:
                # tolerate different arg ordering
                _, _, h_new = self.model.elbo_step(h, X_obs, Y_obs)
                return h_new

        # Stateless: nothing to update
        return h


# -------------------------
# Probe rollout
# -------------------------
@torch.no_grad()
def eval_probe_timeseries(
    *,
    adapter: ModelAdapter,
    synth_truth: SyntheticE1,
    x_probe: np.ndarray,
    K: int,
    device: torch.device,
    double: bool,
    T: Optional[int] = None,
    probe_seed: int = 123,
    data_seed: int = 0,
) -> ProbeOut:
    x_probe = np.asarray(x_probe)
    if x_probe.ndim == 1:
        x_probe = x_probe[:, None]

    synth_stream = _clone_synth_with_seed(synth_truth, seed=int(data_seed))

    T_truth = int(getattr(synth_truth, "T", 12000))
    if T is None:
        T = T_truth
    T = int(min(int(T), T_truth))

    g_probe = torch.Generator(device="cpu").manual_seed(int(probe_seed))

    x_b = _to_torch(x_probe, device=device, double=double)[None, ...]  # (1,G,1)
    h = adapter.init_state(device=device, double=double)

    mu_true_all, sig_true_all, y_probe_all = [], [], []
    mu_samps_all, var_samps_all = [], []
    mu_hat_all = []
    var_epi_all, var_ale_all, var_tot_all = [], [], []
    nll_all, mse_all = [], []

    it = iter(synth_stream)

    for t in range(1, T + 1):
        mu_true, sig_true = true_mu_sigma(
            synth=synth_truth, t=t, x_probe=x_probe, device=device, double=double
        )
        mu_true_all.append(mu_true)
        sig_true_all.append(sig_true)

        # sample probe y from truth (per-x)
        dtype = torch.float64 if double else torch.float32
        mu_t = torch.from_numpy(mu_true).to(dtype=dtype)
        sig_t = torch.from_numpy(sig_true).to(dtype=dtype)
        eps = torch.randn(mu_t.shape, generator=g_probe, dtype=dtype)
        y_probe = (mu_t + sig_t * eps).cpu().numpy()
        y_probe_all.append(y_probe)

        # model prediction at probe points (K samples)
        mu_k, var_k = adapter.predict(h, x_b, K=K)  # var_k is variance

        mu_samps_all.append(mu_k.detach().cpu().numpy())
        var_samps_all.append(var_k.detach().cpu().numpy())

        mu_hat = mu_k.mean(dim=0)                        # (G,1)
        var_epi = mu_k.var(dim=0, unbiased=False)        # (G,1)
        var_ale = var_k.mean(dim=0)                      # (G,1)
        var_tot = var_epi + var_ale                      # (G,1)

        mu_hat_all.append(mu_hat.detach().cpu().numpy())
        var_epi_all.append(var_epi.detach().cpu().numpy())
        var_ale_all.append(var_ale.detach().cpu().numpy())
        var_tot_all.append(var_tot.detach().cpu().numpy())

        y_t = _to_torch(y_probe, device=device, double=double)  # (G,1)
        nll = _mixture_nll(y_t, mu_k, var_k).detach().cpu().numpy()  # (G,)
        mse = ((mu_hat - y_t) ** 2).sum(dim=-1).detach().cpu().numpy()  # (G,)

        nll_all.append(nll)
        mse_all.append(mse)

        # update with incoming observed set D_t
        out = next(it)
        if not (isinstance(out, (tuple, list)) and len(out) >= 2):
            raise ValueError("SyntheticE1 iterator must yield at least (X_t, Y_t, ...)")

        X_t, Y_t = out[0], out[1]

        if not torch.is_tensor(X_t):
            X_obs = _to_torch(np.asarray(X_t), device=device, double=double)
        else:
            X_obs = X_t.to(device=device)
            X_obs = X_obs.double() if double else X_obs.float()

        if not torch.is_tensor(Y_t):
            Y_obs = _to_torch(np.asarray(Y_t), device=device, double=double)
        else:
            Y_obs = Y_t.to(device=device)
            Y_obs = Y_obs.double() if double else Y_obs.float()

        X_obs = _ensure_bn1(X_obs)
        Y_obs = _ensure_bn1(Y_obs)

        h = adapter.update_state(h, X_obs, Y_obs, double=double)

    return ProbeOut(
        x_probe=x_probe,
        mu_true=np.stack(mu_true_all, axis=0),
        sig_true=np.stack(sig_true_all, axis=0),
        y_probe=np.stack(y_probe_all, axis=0),
        mu_samps=np.stack(mu_samps_all, axis=0),
        var_samps=np.stack(var_samps_all, axis=0),
        mu_hat=np.stack(mu_hat_all, axis=0),
        var_epi=np.stack(var_epi_all, axis=0),
        var_ale=np.stack(var_ale_all, axis=0),
        var_tot=np.stack(var_tot_all, axis=0),
        nll_pt=np.stack(nll_all, axis=0),
        mse_pt=np.stack(mse_all, axis=0),
    )


# -------------------------
# Load saved ProbeOut (.npz)
# -------------------------
def load_probe_out_npz(npz_path: Path) -> ProbeOut:
    d = np.load(str(npz_path), allow_pickle=False)
    return ProbeOut(
        x_probe=d["x_probe"],
        mu_true=d["mu_true"],
        sig_true=d["sig_true"],
        y_probe=d["y_probe"],
        mu_samps=d["mu_samps"],
        var_samps=d["var_samps"],
        mu_hat=d["mu_hat"],
        var_epi=d["var_epi"],
        var_ale=d["var_ale"],
        var_tot=d["var_tot"],
        nll_pt=d["nll_pt"],
        mse_pt=d["mse_pt"],
    )


# -------------------------
# Plotting
# -------------------------
def _model_colors() -> Dict[str, str]:
    return {
        "LT_structured": "tab:blue",
        "LT_unstructured": "tab:purple",
        "DSSM": "tab:orange",
        "VRNN": "tab:red",
        "BBB": "tab:green",
        "DeepEns": "tab:brown",
        "MC-DO": "tab:gray",
        "MC_DO": "tab:gray",
        "MCDO": "tab:gray",
    }


def _pretty_name(model_key: str) -> str:
    aliases = {
        "LT_structured": "LT-Structured",
        "LT_unstructured": "LT-Unstructured",
        "LT-Structured": "LT-Structured",
        "LT-Unstructured": "LT-Unstructured",

        "MC-DO": "MC-DO",
        "MC_DO": "MC-DO",
        "MCDO": "MC-DO",

        "DeepEns": "DeepEns",
        "BBB": "BBB",
        "VRNN": "VRNN",
        "DSSM": "DSSM",
        "DetMLP": "DetMLP",
        "MLP": "MLP",
    }
    return aliases.get(model_key, model_key)


def plot_probe_figs(
    *,
    outs: Dict[str, ProbeOut],
    out_dir: Path,
    synth_truth: SyntheticE1,
    smooth_win: int = 200,
    max_T: Optional[int] = None,
    show_titles: bool = True,
):
    """
    Writes:
      - For EACH (model, x*): mean vs t with GT mean and ±2σ bands (GT + model total)
      - For EACH (model, x*): variance decomposition (epi/ale/total + GT σ²)
      - For EACH x*: NLL overlay across models
      - For EACH x*: MSE overlay across models

    Also annotates regime regions (A,B,C,A') on all plots.
    Saves BOTH .png and .pdf for every figure.
    """
    _ensure_dir(out_dir)
    colors = _model_colors()

    first = next(iter(outs.values()))
    T_full = int(first.mu_hat.shape[0])
    T = T_full if max_T is None else min(T_full, int(max_T))

    xg = first.x_probe[:, 0]  # (G,)

    # -------------------------
    # MEAN vs t (PER MODEL, PER x*)
    # -------------------------
    for gi, xval in enumerate(xg):
        mu_true = first.mu_true[:T, gi, 0]
        sig_true = first.sig_true[:T, gi, 0]

        t_gt, mu_gt_s = _smooth_with_t(mu_true, smooth_win)
        _, sig_gt_s = _smooth_with_t(sig_true, smooth_win)

        for mk, out in outs.items():
            name = _pretty_name(mk)
            c = MODEL_COLORS.get(name, "black")

            mu_hat = out.mu_hat[:T, gi, 0]
            std_tot = np.sqrt(np.maximum(out.var_tot[:T, gi, 0], 1e-12))

            t_m, mu_m_s = _smooth_with_t(mu_hat, smooth_win)
            _, std_m_s = _smooth_with_t(std_tot, smooth_win)

            plt.figure(figsize=(7.2, 3.6))

            # GT
            plt.plot(t_gt, mu_gt_s, color="black", linewidth=2.2, label="GT")
            plt.fill_between(
                t_gt,
                mu_gt_s - 2.0 * sig_gt_s,
                mu_gt_s + 2.0 * sig_gt_s,
                color="black",
                alpha=0.12,
                linewidth=0.0,
                label="GT ±2σ",
            )

            # Model
            plt.plot(t_m, mu_m_s, color=c, label=name)
            plt.fill_between(
                t_m,
                mu_m_s - 2.0 * std_m_s,
                mu_m_s + 2.0 * std_m_s,
                color=c,
                alpha=0.10,
                linewidth=0.0,
                label=f"{name} ±2σ",
            )

            if show_titles:
                plt.title(f"{name} mean @ x={xval:.2f} (smooth={smooth_win})")

            plt.xlabel(r"$t$")
            plt.ylabel(r"$\mu$")
            plt.grid(alpha=GRID_ALPHA)
            plt.legend(frameon=False, ncol=2)

            ax = plt.gca()
            _annotate_regimes(ax, synth_truth=synth_truth, T=T)

            plt.tight_layout()
            _savefig_both(out_dir / f"{mk}_probe_mu_x{xval:.2f}")
            plt.close()

    # -------------------------
    # VARIANCE DECOMP (PER MODEL, PER x*)
    # -------------------------
    for gi, xval in enumerate(xg):
        gt_sig2 = first.sig_true[:T, gi, 0] ** 2
        t_gt, gt_sig2_s = _smooth_with_t(gt_sig2, smooth_win)

        for mk, out in outs.items():
            name = _pretty_name(mk)
            c = MODEL_COLORS.get(name, "black")

            ve = np.maximum(out.var_epi[:T, gi, 0], 0.0)
            va = np.maximum(out.var_ale[:T, gi, 0], 0.0)
            vt = np.maximum(out.var_tot[:T, gi, 0], 0.0)

            t_e, ve_s = _smooth_with_t(ve, smooth_win)
            t_a, va_s = _smooth_with_t(va, smooth_win)
            t_t, vt_s = _smooth_with_t(vt, smooth_win)

            plt.figure(figsize=(7.2, 3.4))
            plt.plot(t_e, ve_s, color=c, linestyle=":", label="epistemic")
            plt.plot(t_a, va_s, color=c, linestyle="--", label="aleatoric")
            plt.plot(t_t, vt_s, color=c, linestyle="-", label="total")
            plt.plot(t_gt, gt_sig2_s, color="black", linestyle=":", linewidth=2.0, label="GT σ²")

            if show_titles:
                plt.title(f"{name} variance @ x={xval:.2f} (smooth={smooth_win})")

            plt.xlabel(r"$t$")
            plt.ylabel(r"$\sigma^2$")
            plt.ylim(bottom=0.0)
            plt.grid(alpha=GRID_ALPHA)
            plt.legend(frameon=False, ncol=2)

            ax = plt.gca()
            _annotate_regimes(ax, synth_truth=synth_truth, T=T)

            plt.tight_layout()
            _savefig_both(out_dir / f"{mk}_probe_var_decomp_x{xval:.2f}")
            plt.close()

    # -------------------------
    # NLL overlay (per x*)
    # -------------------------
    for gi, xval in enumerate(xg):
        plt.figure(figsize=(7.2, 3.4))
        for mk, out in outs.items():
            name = _pretty_name(mk)
            c = MODEL_COLORS.get(name, "black")

            nll = out.nll_pt[:T, gi]
            tt, nll_s = _smooth_with_t(nll, smooth_win)
            plt.plot(tt, nll_s, color=c, label=name)

        if show_titles:
            plt.title(f"Probe mixture NLL @ x={xval:.2f} (smooth={smooth_win})")

        plt.xlabel(r"$t$")
        plt.ylabel("NLL")
        plt.grid(alpha=GRID_ALPHA)
        plt.legend(frameon=False, ncol=2)

        ax = plt.gca()
        _annotate_regimes(ax, synth_truth=synth_truth, T=T)

        plt.tight_layout()
        _savefig_both(out_dir / f"probe_nll_overlay_x{xval:.2f}")
        plt.close()

    # -------------------------
    # MSE overlay (per x*)
    # -------------------------
    for gi, xval in enumerate(xg):
        plt.figure(figsize=(7.2, 3.4))
        for mk, out in outs.items():
            name = _pretty_name(mk)
            c = MODEL_COLORS.get(name, "black")

            mse = out.mse_pt[:T, gi]
            tt, mse_s = _smooth_with_t(mse, smooth_win)
            plt.plot(tt, mse_s, color=c, label=name)

        if show_titles:
            plt.title(f"Probe MSE @ x={xval:.2f} (smooth={smooth_win})")

        plt.xlabel(r"$t$")
        plt.ylabel("MSE")
        plt.grid(alpha=GRID_ALPHA)
        plt.legend(frameon=False, ncol=2)

        ax = plt.gca()
        _annotate_regimes(ax, synth_truth=synth_truth, T=T)

        plt.tight_layout()
        _savefig_both(out_dir / f"probe_mse_overlay_x{xval:.2f}")
        plt.close()


# -------------------------
# Run (no argparse)
# -------------------------
if __name__ == "__main__":
    # ===== USER CONFIG =====
    seed_root = Path(r"C:\Users\ohaq\OneDrive - RTX\Documents\LatentTrack\results\synthetic_e1_opt\seed_1600")
    seed_root = Path(r"C:\Users\ohaq\OneDrive - RTX\Documents\LatentTrack\results\synthetic_e1_no_opt\seed_1100")

    models_to_run = [
        "LT_structured",
        "LT_unstructured",
        "BBB",
        "DeepEns",
        "MC-DO",
        "DSSM",
        "VRNN",
    ]

    # fixed x points => per-x MSE/NLL vs t
    x_probe = np.array([-1.5, -0.5, 0.0, 0.5, 1.5], dtype=np.float32)[:, None]

    # MC samples
    K = 100

    # smoothing: set to 1 for no smoothing
    smooth_win = 1

    # optionally shorten time horizon
    max_T = None

    # separate seeds
    data_seed = 0
    probe_seed = 123

    SHOW_TITLES = False   # switch titles on/off
    LOAD_SAVED = False     # <-- OPTION: if True, load probe_eval_*.npz instead of re-evaluating models
    SAVE_NPZ = True       # if you re-evaluate, save npz

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    double = False        # keep consistent with trained models unless you have a reason

    out_dir = seed_root / "fixed_grid_figs"
    _ensure_dir(out_dir)

    # Build truth synth from first cfg we find (or defaults)
    first_cfg: Optional[Dict[str, Any]] = None
    for mk in models_to_run:
        cfg_path = seed_root / mk / "run_cfg.json"
        if cfg_path.exists():
            first_cfg = load_json(cfg_path)
            break
    if first_cfg is None:
        first_cfg = {}
    sp = synth_params_from_cfg(first_cfg)

    # truth-only object used for mu(x,t), sigma(x,t) AND for regime annotation
    synth_truth = SyntheticE1(
        T=int(sp["T"]),
        seed=int(sp.get("seed", 0)),
        N_t=int(sp["N_t"]),
        sigma0=float(sp["sigma0"]),
        sigma1=float(sp["sigma1"]),
        a=float(sp["a"]),
        sigma2=float(sp["sigma2"]),
    )

    outs: Dict[str, ProbeOut] = {}

    if LOAD_SAVED:
        # load precomputed probe outputs
        for mk in models_to_run:
            npz_path = out_dir / f"probe_eval_{mk}.npz"
            if not npz_path.exists():
                print(f"[warn] missing saved npz: {npz_path} (skip)")
                continue
            outs[mk] = load_probe_out_npz(npz_path)
            print(f"[load] {mk}: {npz_path.name}")
    else:
        # re-evaluate models by running filtering + probing
        for mk in models_to_run:
            run_dir = seed_root / mk
            if not run_dir.exists():
                print(f"[warn] missing model dir: {run_dir} (skip)")
                continue

            model, cfg = load_model_from_run_dir(run_dir, device=device, double=double)
            adapter = ModelAdapter(model=model, cfg=cfg, model_key=mk)

            print(f"[eval] {mk}: K={K}  G={x_probe.shape[0]}  T={(max_T or sp['T'])}  device={device}")
            out = eval_probe_timeseries(
                adapter=adapter,
                synth_truth=synth_truth,
                x_probe=x_probe,
                K=K,
                device=device,
                double=double,
                T=max_T,
                probe_seed=probe_seed,
                data_seed=data_seed,
            )
            outs[mk] = out

            if SAVE_NPZ:
                np.savez_compressed(
                    out_dir / f"probe_eval_{mk}.npz",
                    x_probe=out.x_probe,
                    mu_true=out.mu_true,
                    sig_true=out.sig_true,
                    y_probe=out.y_probe,
                    mu_samps=out.mu_samps,
                    var_samps=out.var_samps,
                    mu_hat=out.mu_hat,
                    var_epi=out.var_epi,
                    var_ale=out.var_ale,
                    var_tot=out.var_tot,
                    nll_pt=out.nll_pt,
                    mse_pt=out.mse_pt,
                )

    if len(outs) == 0:
        raise RuntimeError("No models available. Check models_to_run and/or saved npz files.")

    plot_probe_figs(
        outs=outs,
        out_dir=out_dir,
        synth_truth=synth_truth,
        smooth_win=smooth_win,
        max_T=max_T,
        show_titles=SHOW_TITLES,
    )
    print(f"[done] wrote probe figs to: {out_dir}")
