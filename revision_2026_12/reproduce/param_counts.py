"""Parameter count of every trained model, per dataset, read from the n_params field that filter_train.py writes
(the count of the model that was trained). Prints a table and writes param_counts.csv.
usage: python3 param_counts.py [RESULTS_ROOT ...]   (default: ../results/r15_patience10 and ../results/r13_stride32)"""
import csv, glob, json, os, sys
H = os.path.dirname(os.path.abspath(__file__))
roots = sys.argv[1:] or [os.path.join(H, "..", "results", r) for r in ("r15_patience10", "r13_stride32")]
rows = {}
for r in roots:
    for f in glob.glob(os.path.join(r, "*", "*", "seed_*", "final_test.json")):
        F = json.load(open(f)); rows.setdefault((F["ds"], F["model"]), F["n_params"])
ref = {ds: n for (ds, m), n in rows.items() if m == "VRNN"}
with open("param_counts.csv", "w", newline="") as fh:
    w = csv.writer(fh); w.writerow(["dataset", "model", "params", "vs_VRNN_percent"])
    for (ds, m), n in sorted(rows.items()):
        pct = "" if ds not in ref else f"{100*(n-ref[ds])/ref[ds]:+.1f}"
        w.writerow([ds, m, n, pct]); print(f"{ds:10s} {m:34s} {n:7,d} {pct}")
