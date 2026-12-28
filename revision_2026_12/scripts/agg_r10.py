"""Summary of the continued-training round (r10) on cleaned Jena, next to the original 6-epoch checkpoints
(r7_jena_clean_25) for the same seeds and the online-gradient / static / persistence baselines.
Per seed: temporal mean, upper-1% trimmed mean and median of per-step NLL and MSE (paper definitions).
Across seeds: median and IQR. Plain means are the headline; trimmed numbers go in the appendix table.
usage: agg_r10.py <seeds comma list> <out_prefix>   (writes <out_prefix>.json and <out_prefix>_*.tex)"""
import json, sys
from pathlib import Path
import numpy as np

R = Path(__file__).resolve().parents[1] / "results"
CONT, ORIG = R / "r10_continued", json.loads((R / "r7_jena_clean_25" / "jena25_summary.json").read_text())["per_seed"]
MODELS = [("LT_structured", "LT (Structured)"), ("LT_unstructured", "LT (Unstructured)"), ("DSSM", "DSSM"), ("VRNN", "VRNN")]
BASE = [("OGD-SGD-x", "Online SGD (MLP)"), ("OGD-Adam-x", "Online Adam (MLP)"), ("Static-MLP-x", "Static MLP"),
        ("Persistence (Gaussian, online var)", "Persistence")]
CAP = 100  # extra-epoch cap (raised from 50 to 100 on Dec 26)
FIXED = [0, 600, 1200, 1800, 2400]
seeds = [int(s) for s in sys.argv[1].split(",")]; outp = sys.argv[2]

def stats(v):
    v = np.asarray(v, float)
    return dict(n=len(v), median=float(np.median(v)), q25=float(np.quantile(v, .25)), q75=float(np.quantile(v, .75)), mean=float(v.mean()))

def done(d):
    # runs from the earlier 20-epoch cap carry no early_stopped flag: fewer than 20 epochs means they early-stopped
    return d.get("early_stopped", d["epochs_run"] < 20) or d["epochs_run"] >= CAP

res, per = {}, {}
for m, _ in MODELS:
    rows = {}
    for s in seeds:
        f = CONT / m / f"seed_{s}" / "final_test.json"
        if f.exists():
            d = json.loads(f.read_text())
            if done(d): rows[s] = d
    per[m] = {s: dict(best=d["best"], latest=d.get("latest"), best_epoch=d["best_extra_epochs"], epochs_run=d["epochs_run"],
                      early_stopped=bool(d.get("early_stopped", d["epochs_run"] < 20))) for s, d in rows.items()}
    ss = sorted(rows); o = ORIG.get(m, {})
    r = {"seeds": ss}
    for k in ("nll_mean", "nll_trim", "nll_med", "mse_mean", "mse_trim", "mse_med"):
        r["continued_" + k] = stats([rows[s]["best"]["test_" + k] for s in ss]) if ss else None
        r["original_" + k] = stats([o[str(s)][k] for s in ss if str(s) in o]) if ss else None
    r["best_epoch"] = stats([rows[s]["best_extra_epochs"] for s in ss]) if ss else None
    r["n_early_stopped"] = int(sum(bool(rows[s].get("early_stopped", rows[s]["epochs_run"] < 20)) for s in ss))
    res[m] = r
for b, _ in BASE:
    o = ORIG.get(b, {})
    res[b] = {k: stats([v[k] for v in o.values()]) for k in ("nll_mean", "nll_trim", "nll_med", "mse_mean", "mse_trim", "mse_med")} | {"n": len(o)}
lvb = {m: {s: per[m][s] for s in FIXED if s in per[m] and per[m][s]["latest"]} for m, _ in MODELS}
Path(outp + ".json").write_text(json.dumps({"seeds_requested": seeds, "summary": res, "per_seed": per, "latest_vs_best": lvb}, indent=1))

f = lambda st: "--" if not st else f"{st['median']:.2f} [{st['q25']:.2f}, {st['q75']:.2f}]"
def table(kind, cap, label):
    L = [r"\begin{table}[t]", r"\centering", r"\small", r"\caption{" + cap + "}", r"\label{" + label + "}",
         r"\begin{tabular}{lccccc}", r"\toprule",
         r"Model & seeds & \multicolumn{2}{c}{NLL} & \multicolumn{2}{c}{MSE} \\",
         r" & & 6 epochs & continued & 6 epochs & continued \\", r"\midrule"]
    for m, nm in MODELS:
        r = res[m]; L.append(f"{nm} & {len(r['seeds'])} & {f(r['original_nll_' + kind])} & {f(r['continued_nll_' + kind])} & "
                             f"{f(r['original_mse_' + kind])} & {f(r['continued_mse_' + kind])} \\\\")
    L.append(r"\midrule")
    for b, nm in BASE:
        r = res[b]; L.append(f"{nm} & {r['n']} & \\multicolumn{{2}}{{c}}{{{f(r['nll_' + kind])}}} & \\multicolumn{{2}}{{c}}{{{f(r['mse_' + kind])}}} \\\\")
    L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    return "\n".join(L) + "\n"
Path(outp + "_plain.tex").write_text(table("mean", "Cleaned Jena Climate, one step ahead: median [IQR] across seeds of the temporal mean "
    "per-step NLL and MSE on the test stream. ``6 epochs'' are the original checkpoints; ``continued'' resumes each from them "
    "on the first 90\\% of the training stream, early-stopping on the mean NLL of the last 10\\% (patience 3, at most 50 extra "
    "epochs), and scores the best checkpoint once on test. Lower is better.", "tab:rev_continued"))
Path(outp + "_trim.tex").write_text(table("trim", "As Table~\\ref{tab:rev_continued}, with the upper-1\\% trimmed temporal mean.",
    "tab:rev_continued_trim"))
L = [r"\begin{table}[t]", r"\centering", r"\small", r"\caption{Continued training: test mean NLL and MSE of the best-validation "
     r"checkpoint and of the latest checkpoint, for five fixed seeds.}", r"\label{tab:rev_latest_best}",
     r"\begin{tabular}{llccccc}", r"\toprule", r"Model & seed & epochs & NLL best & NLL latest & MSE best & MSE latest \\", r"\midrule"]
for m, nm in MODELS:
    for s, v in sorted(lvb[m].items()):
        L.append(f"{nm} & {s} & {v['epochs_run']} & {v['best']['test_nll_mean']:.3f} & {v['latest']['test_nll_mean']:.3f} & "
                 f"{v['best']['test_mse_mean']:.2f} & {v['latest']['test_mse_mean']:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
Path(outp + "_latest_best.tex").write_text("\n".join(L) + "\n")
for m, nm in MODELS:
    r = res[m]; print(f"{nm:18s} n={len(r['seeds'])} NLL mean 6ep {f(r['original_nll_mean'])} -> cont {f(r['continued_nll_mean'])} | "
                      f"MSE mean 6ep {f(r['original_mse_mean'])} -> cont {f(r['continued_mse_mean'])}")
for b, nm in BASE:
    r = res[b]; print(f"{nm:18s} n={r['n']} NLL mean {f(r['nll_mean'])} | MSE mean {f(r['mse_mean'])}")
