# Median and range over seeds of test metrics on measured hours, from calib_test_scored.json (rescore_filter.py)
import sys, json, glob, numpy as np
R = "/home/claude/latenttrack/revision_2026_12/results/" + (sys.argv[2] if len(sys.argv) > 2 else "r13_filter")
for m in ["LT_unstructured", "LT_structured", "v3", "VRNN", "DSSM", "GRU"]:
    D = [json.load(open(f)) for f in sorted(glob.glob(f"{R}/{sys.argv[1]}/{m}/seed_*/calib_test_scored.json"))]
    if not D: continue
    g = lambda k: np.array([d[k] for d in D])
    print(f"{m:16s} n={len(D)} NLL med {np.median(g('nll_mean')):.3f} [{g('nll_mean').min():.3f},{g('nll_mean').max():.3f}]  MSE med {np.median(g('mse_mean')):.4f}  CRPS med {np.median(g('crps_mean')):.3f}  cov90 med {np.median(g('cov90')):.2f}  calib med {np.median(g('calib_err')):.3f}")
