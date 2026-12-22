"""25-seed summary of the cleaned Jena evaluation (inputs with the -9999 code set to 0), plus the
persistence and online-gradient baselines. Per seed: temporal mean, upper-1% trimmed mean and median of
the per-step NLL and MSE (paper definitions); across seeds: median and IQR, and the catastrophic failure
rate (max per-step NLL > 1e6, as in the paper). CRPS and 90% coverage use a Gaussian with the model's
predictive mean and total variance (for LT this approximates its K-sample mixture).
usage: jena25_summary.py <eval_root with seed_<s>/<model>/test_metrics.npz> <ogd results dir> <out.json>"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.special import erf

MODELS = ["LT_structured", "LT_unstructured", "DSSM", "VRNN", "MC-DO", "DeepEns", "BBB"]
Z90 = 1.6448536269514722
def trim(a):
    q = np.quantile(a, 0.99, method="higher"); return float(a[a <= q].mean())
def crps(mu, var, y):
    s = np.sqrt(np.maximum(var, 1e-12)); z = (y - mu) / s
    return s * (z * erf(z / np.sqrt(2)) + 2 * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) - 1 / np.sqrt(np.pi))
def per_run(nll, se, mu, var, y):
    c = crps(mu, var, y)
    return dict(nll_mean=float(nll.mean()), nll_trim=trim(nll), nll_med=float(np.median(nll)), nll_max=float(nll.max()),
                mse_mean=float(se.mean()), mse_trim=trim(se), mse_med=float(np.median(se)),
                crps_trim=trim(c), cov90=float(np.mean(np.abs(y - mu) <= Z90 * np.sqrt(var))))
def flat(z, k):
    a = z[k]; return a.reshape(len(a), -1).mean(1)

root, ogd_root, outp = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
res = {}
y0 = None
for sd in sorted(root.glob("seed_*"), key=lambda p: int(p.name.split("_")[1])):
    s = int(sd.name.split("_")[1])
    for m in MODELS:
        f = sd / m / "test_metrics.npz"
        if not f.exists(): continue
        z = np.load(f); y = flat(z, "series__y"); y0 = y
        res.setdefault(m, {})[s] = per_run(flat(z, "series__nll_pt"), flat(z, "series__mse_pt"), flat(z, "series__mean"), flat(z, "series__var_tot"), y)
for d in sorted(ogd_root.glob("*_s*")):
    sm = json.loads((d / "summary.json").read_text()); z = np.load(d / "test_metrics.npz")
    mu, var, y = z["series__mean"].ravel(), z["series__var_tot"].ravel(), z["series__y"].ravel()
    if "y_std" in sm: mu, var, y = mu * sm["y_std"] + sm["y_mean"], var * sm["y_std"] ** 2, y * sm["y_std"] + sm["y_mean"]
    nll = 0.5 * (np.log(2 * np.pi * var) + (y - mu) ** 2 / var)
    res.setdefault(sm["model"], {})[int(sm["seed"])] = per_run(nll, (y - mu) ** 2, mu, var, y)
# persistence (y_hat_t = y_{t-1}) with causal online variance; no training data used
e = y0[1:] - y0[:-1]; var = np.cumsum(np.r_[0, e[:-1] ** 2]) / np.maximum(np.arange(len(e)), 1); ok = np.arange(len(e)) >= 2
mu, yy, var = y0[:-1][ok], y0[1:][ok], var[ok]
res["Persistence (Gaussian, online var)"] = {0: per_run(0.5 * (np.log(2 * np.pi * var) + (yy - mu) ** 2 / var), (yy - mu) ** 2, mu, var, yy)}

summary = {}
for m, by in res.items():
    keys = next(iter(by.values())).keys(); ss = sorted(by)
    row = {"n_seeds": len(ss), "seeds": ss}
    for k in keys:
        v = np.array([by[s][k] for s in ss])
        row[k] = dict(median=float(np.median(v)), q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)), min=float(v.min()), max=float(v.max()))
    row["failure_rate_nll_max_gt_1e6"] = float(np.mean([by[s]["nll_max"] > 1e6 for s in ss]))
    summary[m] = row
outp.write_text(json.dumps({"per_seed": res, "summary": summary}, indent=1))
print(f"{'model':36s} n  {'NLL trim med [IQR]':24s} {'NLL mean med':12s} {'MSE trim med [IQR]':24s} {'MSE mean med':12s} {'CRPS trim':9s} {'cov90':6s} fail")
for m, r in summary.items():
    f = lambda k: f"{r[k]['median']:.3g} [{r[k]['q25']:.3g},{r[k]['q75']:.3g}]"
    print(f"{m:36s} {r['n_seeds']:<2d} {f('nll_trim'):24s} {r['nll_mean']['median']:<12.4g} {f('mse_trim'):24s} {r['mse_mean']['median']:<12.4g} {r['crps_trim']['median']:<9.3g} {r['cov90']['median']:<6.3f} {r['failure_rate_nll_max_gt_1e6']:.2f}")
