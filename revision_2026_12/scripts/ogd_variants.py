"""Online-gradient and static MLP variants on cleaned Jena (results/jenac): paper-protocol robust metrics
(upper 1% trim with np.quantile(method='higher'), mean, median), raw target units, median [min,max] over seeds."""
import json, re, sys
from pathlib import Path
import numpy as np
root = Path("/home/user/campaign/code/lt_faithful/results/jenac")
def trim(a): q = np.quantile(a, 0.99, method="higher"); return float(a[a <= q].mean())
by = {}
for d in sorted(root.iterdir()):
    if not (d / "summary.json").exists(): continue
    s = json.loads((d / "summary.json").read_text()); z = np.load(next(d.rglob("test_metrics.npz")))
    mse = z["series__mse_pt"].reshape(len(z["series__mse_pt"]), -1).mean(1); nll = z["series__nll_pt"].reshape(len(z["series__nll_pt"]), -1).mean(1)
    if "y_std" in s: sd = s["y_std"]; mse = mse * sd ** 2; nll = nll + np.log(sd)
    v = d.name.rsplit("_s", 1)[0]
    by.setdefault(v, {"seeds": [], "opt": s.get("opt"), "lr": [], "params": s.get("params"), "lags": s.get("lags")})
    r = by[v]; r["seeds"].append(int(d.name.rsplit("_s", 1)[1])); r["lr"].append(s.get("lr"))
    for k, f in (("nll_trim", trim(nll)), ("nll_mean", nll.mean()), ("nll_med", np.median(nll)), ("mse_trim", trim(mse)), ("mse_mean", mse.mean()), ("mse_med", np.median(mse))):
        r.setdefault(k, []).append(float(f))
for v, r in by.items():
    print(f"{v:22s} n={len(r['seeds'])} lr={r['lr']} " + "  ".join(f"{k} {np.median(r[k]):.3g} [{min(r[k]):.3g},{max(r[k]):.3g}]" for k in ("nll_trim", "nll_mean", "nll_med", "mse_trim", "mse_med")))
Path(sys.argv[1] if len(sys.argv) > 1 else "/home/user/r3/lt/r8/ogd_variants.json").write_text(json.dumps(by, indent=1))
