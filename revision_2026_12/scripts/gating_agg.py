import json, glob, numpy as np
from pathlib import Path
G = Path("/home/user/r3/lt_repo/gating"); rows = {}
for f in sorted(G.glob("*_s*_*.json")):
    m, s, v = f.stem.split("_"); d = json.loads(f.read_text()); rows.setdefault((m, v), {})[s] = d
keys = ("nll_mean", "nll_trim", "nll_med", "mse_mean", "mse_trim", "mse_med")
out = {}
for (m, v), by in sorted(rows.items()):
    seeds = sorted(by); out[f"{m}_{v}"] = {"seeds": seeds, **{k: [by[s][k] for s in seeds] for k in keys}}
    print(f"{m:5s} {v:7s} n={len(seeds)} " + "  ".join(f"{k} {np.median([by[s][k] for s in seeds]):.4g}" for k in keys) + "   seeds " + ",".join(seeds))
Path("/home/user/r3/lt/gating_summary.json").write_text(json.dumps(out, indent=1))
