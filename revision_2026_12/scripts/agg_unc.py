"""Uncertainty metrics per run of run_faithful.py / ogd.py (and Haq's Jena checkpoint evals):
CRPS of a Gaussian with the model's predictive mean and total variance (closed form; an approximation
for LT, whose predictive is a K-sample mixture), central 90% interval coverage and mean width.
Robust stats per seed as in the paper: mean, upper-1% trimmed mean, median over time steps.
Baselines: persistence (y_hat_t = y_{t-1}) and online Gaussian persistence, whose variance at step t
is the mean squared persistence error over steps before t (causal, no training data used)."""
import json, sys
from math import erf
from pathlib import Path
import numpy as np
from scipy.special import erf as verf

Z90 = 1.6448536269514722
def trim(a, p=1.0):
    q = np.quantile(a, 1 - p / 100, method="higher"); return float(a[a <= q].mean())
def crps_gauss(mu, var, y):
    s = np.sqrt(np.maximum(var, 1e-12)); z = (y - mu) / s
    pdf = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi); cdf = 0.5 * (1 + verf(z / np.sqrt(2)))
    return s * (z * (2 * cdf - 1) + 2 * pdf - 1 / np.sqrt(np.pi))
def nll_gauss(mu, var, y):
    return 0.5 * (np.log(2 * np.pi * var) + (y - mu) ** 2 / var)
def stats(mu, var, y):
    c = crps_gauss(mu, var, y); half = Z90 * np.sqrt(var)
    return dict(crps_mean=float(c.mean()), crps_trim=trim(c), crps_med=float(np.median(c)),
                cov90=float(np.mean(np.abs(y - mu) <= half)), width90_med=float(np.median(2 * half)))
def load(npz, summ=None):
    z = np.load(npz); mu = z["series__mean"].ravel(); var = z["series__var_tot"].ravel(); y = z["series__y"].ravel()
    if summ and "y_std" in summ:
        sd, m = summ["y_std"], summ["y_mean"]; mu = mu * sd + m; var = var * sd ** 2; y = y * sd + m
    return mu, var, y
def persistence_rows(y):
    e = y[1:] - y[:-1]; mu = y[:-1]; yy = y[1:]
    var = np.cumsum(np.r_[0, e[:-1] ** 2]) / np.maximum(np.arange(len(e)), 1)
    ok = np.arange(len(e)) >= 2
    r = stats(mu[ok], var[ok], yy[ok]); n = nll_gauss(mu[ok], var[ok], yy[ok])
    r.update(nll_mean=float(n.mean()), nll_trim=trim(n), nll_med=float(np.median(n)))
    return r

if __name__ == "__main__":
    name, pat = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "{m}_s*")
    models = ["LT_structured", "LT_unstructured", "DSSM", "OGD-SGD-x", "OGD-Adam-x", "Static-MLP-x"]
    res, y0 = {}, None
    if name == "jena":
        base = Path("/home/user/r3/lt_repo/out")
        runs = {"LT_structured": {2300: base / "s2300_LTS/test_metrics.npz"}, "LT_unstructured": {2300: base / "s2300_LTU/test_metrics.npz"},
                "DSSM": {2300: base / "s2300_DSSM/test_metrics.npz"}}
        for m, by in runs.items():
            for seed, f in by.items():
                mu, var, y = load(f); y0 = y; res.setdefault(m, {})[seed] = stats(mu, var, y)
    else:
        root = Path("/home/user/campaign/code/lt_faithful/results") / name
        for m in models:
            p = (pat if not m.startswith(("OGD", "Static")) else "{m}_s*").format(m=m)
            for d in sorted(root.glob(p)):
                if not (d / "summary.json").exists(): continue
                s = json.loads((d / "summary.json").read_text()); mu, var, y = load(next(d.rglob("test_metrics.npz")), s); y0 = y
                res.setdefault(m, {})[int(d.name.rsplit("_s", 1)[1])] = stats(mu, var, y)
    out = {m: {"seeds": sorted(by), **{k: [by[s][k] for s in sorted(by)] for k in next(iter(by.values()))}} for m, by in res.items()}
    out["persistence_gauss_online"] = persistence_rows(y0)
    print(f"{name} [{pat}] median across seeds [min,max]")
    for m, d in out.items():
        if m.startswith("persistence"): continue
        print(f"{m:16s} n={len(d['seeds'])} " + "  ".join(f"{k} {np.median(v):.3g} [{min(v):.3g},{max(v):.3g}]" for k, v in d.items() if k != "seeds"))
    print("Gaussian persistence (online var) " + "  ".join(f"{k} {v:.3g}" for k, v in out["persistence_gauss_online"].items()))
    Path(f"/home/user/r3/lt/unc_{name}_{pat.replace('{m}','M').replace('*','')}.json").write_text(json.dumps(out, indent=1))
