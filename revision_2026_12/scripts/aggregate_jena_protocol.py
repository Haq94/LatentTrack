"""Aggregate ETT runs with the metrics of the LatentTrack Jena protocol.

Per seed: temporal mean, median and 1%-trimmed mean (top 1% of time steps removed) of the
per-step NLL and MSE, in raw target units.  Across seeds: median and IQR.  Per time step:
rank of each model (1 = lowest NLL) -> % rank 1, % rank <= 2, mean rank, computed on seeds
where every model has a run.  Catastrophic failure rate: share of seeds whose max per-step
NLL exceeds 1e6.  Persistence (predict the last revealed target) is added as a reference row
for MSE.
"""
import glob, json, sys
from pathlib import Path
import numpy as np

ds = sys.argv[1]
models = sys.argv[2].split(",") if len(sys.argv) > 2 else ["LT_structured", "LT_unstructured", "DSSM", "OGD-SGD-x", "OGD-Adam-x"]
root = Path(__file__).parent / "results" / ds


def load(model, seed_dir):
    s = json.loads((seed_dir / "summary.json").read_text())
    f = next(seed_dir.rglob("test_metrics.npz"))
    d = np.load(f)
    mse = d["series__mse_pt"].reshape(len(d["series__mse_pt"]), -1).mean(1)
    nll = d["series__nll_pt"].reshape(len(d["series__nll_pt"]), -1).mean(1)
    y = d["series__y"].ravel()
    if "y_std" in s:  # standardized-target run: back to raw units
        sd = s["y_std"]; mse = mse * sd ** 2; nll = nll + np.log(sd); y = y * sd + s["y_mean"]
    return mse, nll, y


def trim(v, q=0.99):
    c = np.quantile(v, q); return float(v[v <= c].mean())


runs = {}
for m in models:
    pat = f"{m}_ystd_ep24_wu575_s*" if not m.startswith(("OGD", "Static")) else f"{m}_s*"
    for d in sorted(root.glob(pat)):
        if (d / "summary.json").exists():
            seed = int(d.name.rsplit("_s", 1)[1]); runs.setdefault(m, {})[seed] = load(m, d)

out = {"dataset": ds, "models": {}}
print(f"{ds}: median [IQR] across seeds, raw units")
print(f"{'model':18s} n  {'MSE mean':>20s} {'MSE trim':>20s} {'MSE med':>20s} {'NLL mean':>20s} {'NLL trim':>20s} {'NLL med':>20s} fail")
fmt = lambda v: f"{np.median(v):8.3f} [{np.quantile(v,.25):.2f},{np.quantile(v,.75):.2f}]"
for m, by in runs.items():
    st = {k: [] for k in ["mse_mean", "mse_trim", "mse_med", "nll_mean", "nll_trim", "nll_med"]}; fail = 0
    for seed, (mse, nll, _) in by.items():
        st["mse_mean"].append(mse.mean()); st["mse_trim"].append(trim(mse)); st["mse_med"].append(np.median(mse))
        st["nll_mean"].append(nll.mean()); st["nll_trim"].append(trim(nll)); st["nll_med"].append(np.median(nll))
        fail += int(np.max(nll) > 1e6)
    out["models"][m] = {"seeds": sorted(by), **{k: [float(x) for x in v] for k, v in st.items()}, "fail_rate": fail / len(by)}
    print(f"{m:18s} {len(by):2d} " + " ".join(fmt(st[k]) for k in st) + f" {fail/len(by):.2f}")

# persistence reference (deterministic)
any_run = next(iter(next(iter(runs.values())).values()))
y = any_run[2]; pers = (y[1:] - y[:-1]) ** 2
out["persistence"] = {"mse_mean": float(pers.mean()), "mse_trim": trim(pers), "mse_med": float(np.median(pers))}
print(f"{'Persistence':18s}  1 MSE mean {pers.mean():.3f} trim {trim(pers):.3f} median {np.median(pers):.3f}")

# per-step NLL ranks on common seeds
common = sorted(set.intersection(*[set(v) for v in runs.values()])) if runs else []
if common:
    ms = list(runs); r1 = {m: [] for m in ms}; r2 = {m: [] for m in ms}; mr = {m: [] for m in ms}
    for seed in common:
        L = min(len(runs[m][seed][1]) for m in ms)
        N = np.stack([runs[m][seed][1][-L:] for m in ms])
        R = N.argsort(0).argsort(0) + 1
        for i, m in enumerate(ms):
            r1[m].append((R[i] == 1).mean()); r2[m].append((R[i] <= 2).mean()); mr[m].append(R[i].mean())
    out["ranks"] = {"seeds": common, **{m: {"pct_rank1": float(np.mean(r1[m])), "pct_rank_le2": float(np.mean(r2[m])), "mean_rank": float(np.mean(mr[m]))} for m in ms}}
    print("per-step NLL ranks on seeds", common)
    for m in ms:
        print(f"  {m:18s} rank1 {100*np.mean(r1[m]):5.1f}%  rank<=2 {100*np.mean(r2[m]):5.1f}%  mean rank {np.mean(mr[m]):.2f}")
(root / "jena_protocol_summary.json").write_text(json.dumps(out, indent=2))
