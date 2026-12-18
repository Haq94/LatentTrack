"""Writes rev_tables_lt_v2.tex from results/etth2l/jena_protocol_summary.json (every number read from runs)."""
import json, sys
import numpy as np
d = json.load(open("results/etth2l/jena_protocol_summary.json"))
out = sys.argv[1]
NAMES = {"LT_structured": "LT-Structured", "LT_unstructured": "LT-Unstructured", "DSSM": "DSSM",
         "OGD-SGD-x": "Online gradient (SGD)", "OGD-Adam-x": "Online gradient (Adam)", "Static-MLP-x": "Static MLP (no update)"}
def mi(v):
    v = np.asarray(v, float); q1, m, q3 = np.percentile(v, [25, 50, 75]); return m, q1, q3
def cell(v, prec=2, best=False):
    m, a, b = mi(v); s = f"{m:.{prec}f}"
    if best: s = r"\textbf{" + s + "}"
    return f"${s}$ {{\\scriptsize [{a:.{prec}f}, {b:.{prec}f}]}}"
cols = [("mse_mean", 2), ("mse_trim", 2), ("mse_med", 2), ("nll_mean", 2), ("nll_trim", 2), ("nll_med", 2)]
models = [m for m in NAMES if m in d["models"]]
best = {c: min(models, key=lambda m: mi(d["models"][m][c])[0]) for c, _ in cols}
L = [r"\begin{table}[H]", r"\centering", r"\small",
     r"\caption{ETTh2, online one-step forecasting of oil temperature (inputs: six load series and the last eight revealed oil temperatures, as in FSNet). "
     r"Jena protocol of Section~\ref{sec:expts}: per seed, temporal mean, 1\%-trimmed mean and median of the per-step MSE and NLL on the last 30\% of the series; "
     r"median [interquartile range] across training seeds; raw units ($^\circ$C$^2$ for MSE). Lower is better; bold marks the best median in each column. "
     r"Persistence (repeat the last observed value) is an MSE reference only.}",
     r"\label{tab:rev-lt-etth2}", r"\resizebox{\linewidth}{!}{%", r"\begin{tabular}{lccccccc}", r"\toprule",
     r"Model & Seeds & MSE mean & MSE trim & MSE median & NLL mean & NLL trim & NLL median \\", r"\midrule"]
for m in models:
    r = d["models"][m]
    L.append(f"{NAMES[m]} & {len(r['seeds'])} & " + " & ".join(cell(r[c], p, best[c] == m) for c, p in cols) + r" \\")
p = d["persistence"]
L += [r"\midrule", f"Persistence & -- & ${p['mse_mean']:.2f}$ & ${p['mse_trim']:.2f}$ & ${p['mse_med']:.2f}$ & -- & -- & -- \\\\",
      r"\bottomrule", r"\end{tabular}}", r"\end{table}", ""]
rk = d["ranks"]
L += [r"\begin{table}[H]", r"\centering", r"\small",
      r"\caption{ETTh2: per-step NLL ranks among the probabilistic models above, pooled over the seeds that all models share (" + ", ".join(map(str, rk["seeds"])) + r").}",
      r"\label{tab:rev-lt-etth2-ranks}", r"\begin{tabular}{lccc}", r"\toprule", r"Model & Rank 1 (\%) & Rank $\le 2$ (\%) & Mean rank \\", r"\midrule"]
for m in models:
    if m in rk:
        L.append(f"{NAMES[m]} & {100*rk[m]['pct_rank1']:.1f} & {100*rk[m]['pct_rank_le2']:.1f} & {rk[m]['mean_rank']:.2f} \\\\")
L += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
open(out, "w").write("\n".join(L) + "\n")
print("wrote", out, "models", models, "seeds", {m: d['models'][m]['seeds'] for m in models})
