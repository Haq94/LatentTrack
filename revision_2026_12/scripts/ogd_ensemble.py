"""Online-gradient ensembles on cleaned Jena built from independently trained runs (different seeds):
the predictive is the equal-weight Gaussian mixture of the members' per-step predictives. Cost scales with M."""
import itertools, json, sys
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
root = Path("/home/user/campaign/code/lt_faithful/results/jenac")
def trim(x): q = np.quantile(x, 0.99, method="higher"); return float(x[x <= q].mean())
out = {}
for fam in sys.argv[1:] or ["OGD-SGD-x", "OGD-Adam-x", "Static-MLP-x"]:
    runs = sorted(root.glob(f"{fam}_s*")); M = len(runs)
    Z = [np.load(next(r.rglob("test_metrics.npz"))) for r in runs]
    mu = np.stack([z["series__mean"].ravel() for z in Z]); var = np.stack([z["series__var_tot"].ravel() for z in Z]); y = Z[0]["series__y"].ravel()
    out[fam] = {}
    for m in range(1, M + 1):
        st = []
        for comb in itertools.combinations(range(M), m):
            c = list(comb); lp = -0.5 * (np.log(2 * np.pi * var[c]) + (y - mu[c]) ** 2 / var[c])
            nll = -(logsumexp(lp, 0) - np.log(m)); mean = mu[c].mean(0)
            st.append((trim(nll), trim((y - mean) ** 2)))
        st = np.array(st); out[fam][m] = dict(nll_trim=float(np.median(st[:, 0])), mse_trim=float(np.median(st[:, 1])), n_combos=len(st))
        print(fam, m, out[fam][m])
Path("revision_2026_12/results/r9_scaling").mkdir(parents=True, exist_ok=True)
Path("revision_2026_12/results/r9_scaling/ogd_ensemble.json").write_text(json.dumps(out, indent=1))
