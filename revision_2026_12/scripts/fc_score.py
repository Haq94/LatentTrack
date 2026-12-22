"""Score multi-step forecasts (forecast_eval.py outputs) and simple baselines per horizon.
Baselines at origin s for the target at u = s+h-1, using only targets up to s-1:
  random walk   : mean y_{s-1}; Gaussian variance = mean squared h-step random-walk error over earlier origins
  seasonal naive: mean y_{u-24} (same hour one day earlier); variance estimated the same way
  Static MLP / online SGD / online Adam: their one-step predictive at s (covariates held, no updates)."""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "/home/user/r3/lt"); from agg_unc import crps_gauss, nll_gauss, trim, Z90
F = Path("/home/user/r3/lt/forecast"); RES = Path("/home/user/campaign/code/lt_faithful/results")

def online_var(err, avail):
    # err[s]: error of the forecast made at origin s; it is known once s + avail <= current origin
    c = np.cumsum(np.r_[0.0, err ** 2]); n = np.arange(len(err) + 1)
    v = np.full(len(err), np.nan)
    for s in range(len(err)):
        k = s - avail
        if k >= 5: v[s] = c[k] / n[k]
    return v
def score(mean, var, y, nll=None):
    if nll is None: nll = nll_gauss(mean, var, y)
    se = (mean - y) ** 2; c = crps_gauss(mean, var, y)
    return dict(nll_trim=trim(nll), nll_med=float(np.median(nll)), mse_trim=trim(se), mse_med=float(np.median(se)),
                crps_trim=trim(c), cov90=float(np.mean(np.abs(y - mean) <= Z90 * np.sqrt(var))))
def main(name, hs=(1, 6, 24), base=None, tag=""):
    files = sorted(((base or F) / name).glob("*.npz")); assert files, name
    ref = np.load(files[0]); o = ref["origins"]; y = ref["y_all"]; T = len(y)
    table = {}
    for h in hs:
        u = o + h - 1; rows = {}
        by = {}
        for f in files:
            z = np.load(f); key = f.stem.split("_ep")[0] if "_ep" in f.stem else f.stem
            by.setdefault(key, []).append(score(z[f"h{h}__mean"], z[f"h{h}__var"], z[f"h{h}__y"], z[f"h{h}__nll"]))
        # baselines over every origin s >= 25, then restricted to the forecast origins
        s_all = np.arange(25, T - h + 1)
        for bname, pred in (("Random walk", y[s_all - 1]), ("Seasonal naive", y[s_all + h - 1 - 24])):
            err = y[s_all + h - 1] - pred; v = online_var(err, h)
            keep = np.isin(s_all, o) & ~np.isnan(v)
            idx = np.searchsorted(s_all, o[np.isin(o, s_all[keep])])
            by[bname] = [score(pred[idx], v[idx], y[s_all[idx] + h - 1])]
        if tag == "latent":  # LT-U and DSSM: the h-step predictive with no observations equals the one-step predictive (state frozen)
            frozen = ({"LTU": ["/home/user/r3/lt_repo/out/s2300_LTU"], "DSSM": ["/home/user/r3/lt_repo/out/s2300_DSSM"]} if name == "jena" else
                      {m: [str(x) for x in sorted((RES / name).glob(f"{m}_ep16_wu575_s*"))] for m in ("LT_unstructured", "DSSM")})
            for m, dirs in frozen.items():
                for dd in dirs:
                    z = np.load(next(Path(dd).rglob("test_metrics.npz"))); mu = z["series__mean"].ravel(); va = z["series__var_tot"].ravel()
                    by.setdefault(m, []).append(score(mu[o], va[o], y[u]))
        if name != "jena":
            for m in ("Static-MLP-x", "OGD-SGD-x", "OGD-Adam-x"):
                for d in sorted((RES / name).glob(f"{m}_s*")):
                    z = np.load(next(d.rglob("test_metrics.npz"))); mu = z["series__mean"].ravel(); va = z["series__var_tot"].ravel()
                    if len(mu) != T: print("length mismatch", d, len(mu), T); continue
                    by.setdefault(m, []).append(score(mu[o], va[o], y[u]))
        for k, lst in by.items():
            rows[k] = {m: float(np.median([r[m] for r in lst])) for m in lst[0]}; rows[k]["n"] = len(lst)
        table[h] = rows
    Path(f"/home/user/r3/lt/forecast{tag and "_"+tag}_{name}.json").write_text(json.dumps(table, indent=1))
    for h, rows in table.items():
        print(f"\n{name}  horizon {h} (median across seeds; {len(o)} origins)")
        print(f"{'model':16s} n  NLLtrim NLLmed MSEtrim MSEmed CRPStrim cov90")
        for k, r in rows.items():
            print(f"{k:16s} {r['n']}  {r['nll_trim']:.3g}  {r['nll_med']:.3g}  {r['mse_trim']:.3g}  {r['mse_med']:.3g}  {r['crps_trim']:.3g}  {r['cov90']:.2f}")
if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[2] == "latent": main(sys.argv[1], base=Path("/home/user/r3/lt/forecast_latent"), tag="latent")
    else: main(sys.argv[1])
