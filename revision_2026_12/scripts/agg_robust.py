"""Paper-protocol robust metrics (as in Haq's utils/gen_single_seed_figs.py: upper-tail 1% trim with
np.quantile(method='higher'), median, mean; per time step ranks) for runs of run_faithful.py."""
import glob, json, sys
from pathlib import Path
import numpy as np
root = Path("/home/user/campaign/code/lt_faithful/results") / sys.argv[1]
pat = sys.argv[2] if len(sys.argv) > 2 else "{m}_s*"
models = ["LT_structured", "LT_unstructured", "DSSM", "OGD-SGD-x", "OGD-Adam-x", "Static-MLP-x"]

def trim(a, p=1.0):
    q = np.quantile(a, 1 - p / 100, method="higher"); return float(a[a <= q].mean())

series = {}
for m in models:
    for d in sorted(root.glob((pat if not m.startswith(("OGD", "Static")) else "{m}_s*").format(m=m))):
        if not (d / "summary.json").exists(): continue
        s = json.loads((d / "summary.json").read_text())
        z = np.load(next(d.rglob("test_metrics.npz")))
        mse = z["series__mse_pt"].reshape(len(z["series__mse_pt"]), -1).mean(1)
        nll = z["series__nll_pt"].reshape(len(z["series__nll_pt"]), -1).mean(1)
        y = z["series__y"].ravel()
        if "y_std" in s:
            sd = s["y_std"]; mse = mse * sd ** 2; nll = nll + np.log(sd); y = y * sd + s["y_mean"]
        seed = int(d.name.rsplit("_s", 1)[1]); series.setdefault(m, {})[seed] = (mse, nll, y)
out = {}
print(f"{root.name} [{pat}]  per seed -> median across seeds [min,max]")
for m, by in series.items():
    st = {k: [] for k in ("nll_mean", "nll_trim", "nll_med", "mse_mean", "mse_trim", "mse_med")}
    for seed, (mse, nll, _) in sorted(by.items()):
        st["nll_mean"].append(nll.mean()); st["nll_trim"].append(trim(nll)); st["nll_med"].append(np.median(nll))
        st["mse_mean"].append(mse.mean()); st["mse_trim"].append(trim(mse)); st["mse_med"].append(np.median(mse))
    out[m] = {"seeds": sorted(by), **{k: [float(v) for v in vs] for k, vs in st.items()}}
    print(f"{m:16s} n={len(by)} " + "  ".join(f"{k} {np.median(v):.3g} [{min(v):.3g},{max(v):.3g}]" for k, v in st.items()))
# per-time-step rank-1 share on seeds shared by all models
common = sorted(set.intersection(*[set(v) for v in series.values()])) if series else []
if common and len(series) > 1:
    for key, idx in (("nll", 1), ("mse", 0)):
        r1 = {m: [] for m in series}
        for s in common:
            A = np.stack([series[m][s][idx] for m in series]); best = A.argmin(0)
            for i, m in enumerate(series): r1[m].append(float(np.mean(best == i)))
        print(f"% rank-1 {key} (median over {len(common)} shared seeds): " + ", ".join(f"{m} {100*np.median(v):.1f}" for m, v in r1.items()))
        out[f"rank1_{key}"] = r1
y = next(iter(next(iter(series.values())).values()))[2]; p = (y[1:] - y[:-1]) ** 2
out["persistence"] = dict(mse_mean=float(p.mean()), mse_trim=trim(p), mse_med=float(np.median(p)))
print(f"persistence MSE mean {p.mean():.3g} trim {trim(p):.3g} median {np.median(p):.3g}")
Path(f"/home/user/r3/lt/robust_{root.name}_{pat.replace('{m}','M').replace('*','')}.json").write_text(json.dumps(out, indent=1))
