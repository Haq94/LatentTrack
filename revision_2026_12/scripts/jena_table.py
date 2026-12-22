"""Paper single-seed temporal table (definitions as in Haq's utils/gen_single_seed_figs.py: upper-tail 1% trim
with np.quantile(method='higher'), trimmed median = median of kept steps, % rank-1 and % rank<=2 per step)."""
import json, sys
from pathlib import Path
import numpy as np
ORDER = [("LTS", "LT (Structured)"), ("LTU", "LT (Unstructured)"), ("DSSM", "DSSM"), ("VRNN", "VRNN"),
         ("MCDO", "MC-Dropout"), ("DeepEns", "Deep Ensembles"), ("BBB", "BBB")]
def trim_stats(a):
    q = np.quantile(a, 0.99, method="higher"); k = a[a <= q]
    return dict(mean=float(a.mean()), trim_mean=float(k.mean()), median=float(np.median(a)), trim_median=float(np.median(k)))
def ranks(series):
    X = np.stack(series, 1); order = np.argsort(X, 1); R = np.empty_like(order); np.put_along_axis(R, order, np.arange(1, X.shape[1] + 1)[None].repeat(len(X), 0), 1)
    return [(float(np.mean(R[:, j] == 1) * 100), float(np.mean(R[:, j] <= 2) * 100)) for j in range(X.shape[1])]
def table(root, seed):
    ser = {}
    for k, _ in ORDER:
        f = Path(root) / f"s{seed}_{k}" / "test_metrics.npz"
        if f.exists():
            z = np.load(f); ser[k] = {m: z[f"series__{m}_pt"].reshape(len(z[f"series__{m}_pt"]), -1).mean(1) for m in ("nll", "mse")}
    out = {}
    for metric in ("nll", "mse"):
        ks = list(ser); rk = ranks([ser[k][metric] for k in ks])
        for k, (r1, r2) in zip(ks, rk): out.setdefault(k, {})[metric] = {**trim_stats(ser[k][metric]), "rank1": r1, "rank2": r2}
    return out
if __name__ == "__main__":
    root, seed = sys.argv[1], sys.argv[2]; t = table(root, seed)
    Path(root, f"table_s{seed}.json").write_text(json.dumps(t, indent=1))
    for metric in ("nll", "mse"):
        print(metric.upper(), "  mean / trim mean / median / trim median / %rank1 / %rank<=2")
        for k, nm in ORDER:
            if k in t: r = t[k][metric]; print(f"  {nm:18s} {r['mean']:.4g}  {r['trim_mean']:.4g}  {r['median']:.4g}  {r['trim_median']:.4g}  {r['rank1']:.1f}  {r['rank2']:.1f}")
