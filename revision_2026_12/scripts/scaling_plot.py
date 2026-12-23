"""Accuracy against per-step compute on cleaned Jena, each method scaled with its own setting:
LT (paper checkpoints, 25 seeds) over the number of latent samples K; online SGD over gradient steps per point
(seed 0) and over ensemble size (1-5 independently trained learners); static MLP over ensemble size; DSSM at K=100.
Accuracy: median over seeds of trimmed NLL / MSE. Compute: matmul FLOPs per step (bench_scaling.py)."""
import json
from pathlib import Path
import numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = Path("revision_2026_12/results"); B = json.load(open(R / "r9_scaling/bench_scaling.json"))
J = json.load(open("/home/user/r3/lt/r7/jena25_summary.json"))["per_seed"]
V = json.load(open(R / "r8_cost_ogd/ogd_variants.json")); E = json.load(open(R / "r9_scaling/ogd_ensemble.json"))
def med(d, k): return float(np.median(d[k]))
S = {}
for m, ck in (("LT_structured", "s2300_LTS"), ("LT_unstructured", "s2300_LTU")):
    d = json.load(open(R / f"r9_ksweep/{m}.json")); pts = []
    for K in (1, 5, 10, 25):
        v = [x for x in d.values() if x["K"] == K]
        if len(v) == 25: pts.append((B[f"{ck} K={K}"]["flops_per_step"], np.median([x["nll_trim"] for x in v]), np.median([x["mse_trim"] for x in v]), K))
    pts.append((B[f"{ck} K=100"]["flops_per_step"], np.median([x["nll_trim"] for x in J[m].values()]), np.median([x["mse_trim"] for x in J[m].values()]), 100))
    S[m] = pts
S["DSSM"] = [(B["s2300_DSSM K=100"]["flops_per_step"], np.median([x["nll_trim"] for x in J["DSSM"].values()]), np.median([x["mse_trim"] for x in J["DSSM"].values()]), 100)]
f1 = B["Online SGD inner=1"]["flops_per_step"]
s0 = lambda tag: [i for i, s in enumerate(V[tag]["seeds"]) if s == 0][0]
S["sgd_steps"] = [(B[f"Online SGD inner={k}"]["flops_per_step"], V[t]["nll_trim"][s0(t)], V[t]["mse_trim"][s0(t)], k)
                  for k, t in ((1, "OGD-SGD-x"), (2, "OGD-SGD-x-in2"), (4, "OGD-SGD-x-in4"), (8, "OGD-SGD-x-in8")) if t in V]
S["sgd_ens"] = [(m * f1, E["OGD-SGD-x"][str(m)]["nll_trim"], E["OGD-SGD-x"][str(m)]["mse_trim"], m) for m in range(1, 6)]
fs = B["Static MLP"]["flops_per_step"]
S["static_ens"] = [(m * fs, E["Static-MLP-x"][str(m)]["nll_trim"], E["Static-MLP-x"][str(m)]["mse_trim"], m) for m in range(1, 6)]
Path(R / "r9_scaling/scaling_points.json").write_text(json.dumps(S, indent=1, default=float))
C = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "gray": "#8a8a8a", "ink": "#191919", "ink2": "#666666"}
style = {"LT_structured": ("LT-Structured, K = 1 to 100 samples", C["blue"], "-", "o"),
         "LT_unstructured": ("LT-Unstructured, K = 1 to 100", C["gray"], "--", "o"),
         "sgd_steps": ("Online SGD, 1 to 8 steps per point", C["orange"], "-", "s"),
         "sgd_ens": ("Online SGD, ensemble of 1 to 5", C["orange"], ":", "D"),
         "static_ens": ("Static MLP, ensemble of 1 to 5", C["aqua"], ":", "^"),
         "DSSM": ("DSSM, K = 100", C["gray"], "", "x")}
plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#cccccc", "axes.labelcolor": C["ink2"], "xtick.color": C["ink2"], "ytick.color": C["ink2"]})
fig, axs = plt.subplots(1, 2, figsize=(7.0, 2.8))
for ax, j, lab in ((axs[0], 1, "Trimmed NLL"), (axs[1], 2, "Trimmed MSE")):
    for k, (name, col, ls, mk) in style.items():
        p = np.array([q[:3] for q in S[k]], dtype=float)
        ax.plot(p[:, 0] / 1e3, p[:, j], ls=ls or "none", color=col, marker=mk, ms=4, lw=1.5, label=name, markeredgecolor=(col if mk == "x" else "white"), markeredgewidth=(1.5 if mk == "x" else 0.6))
    ax.set_xscale("log"); ax.set_xlabel("Matrix-multiply kFLOP per step (log)"); ax.set_ylabel(lab)
    ax.grid(True, which="major", color="#eeeeee", lw=0.6); ax.spines[["top", "right"]].set_visible(False)
    if j == 2: ax.set_yscale("log")
axs[0].legend(frameon=False, fontsize=6.5, loc="upper right")
fig.tight_layout(); out = Path("/home/user/campaign/manuscripts/LT")
for ext in ("pdf", "png"): fig.savefig(out / f"rev_scaling_jena.{ext}", dpi=200)
fig.savefig(R / "r9_scaling/rev_scaling_jena.png", dpi=200)
for k, v in S.items(): print(k, [(round(a / 1e3), round(b, 3), round(c, 2), d) for a, b, c, d in v])
