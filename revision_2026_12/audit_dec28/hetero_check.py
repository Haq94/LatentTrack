# Sanity check for MC-Dropout's win on air quality: a memoryless Gaussian whose mean AND log-variance are linear in the current hour's inputs,
# fit by maximum likelihood on the training split, scored on the test split, measured hours only (same data stream as the neural models).
import sys, numpy as np, pandas as pd
from scipy.optimize import minimize
sys.path.insert(0, "/home/claude/latenttrack/revision_2026_12/scripts"); import run_faithful as RF
from pathlib import Path
DSN = sys.argv[1] if len(sys.argv) > 1 else "airqd"
CSV = {"airqd": "/home/user/campaign/data/filter/airq_aoti_change.csv", "windd": "/home/user/campaign/data/filter/wind_hourly_change.csv",
       "trafficd": "/home/user/campaign/data/filter/traffic_hourly_change.csv", "londond": "/home/user/campaign/data/filter/london_change.csv"}[DSN]
xd = len([c for c in pd.read_csv(CSV, nrows=1).columns if c not in ("date", "y_observed", "y", "dy_scaled")])
RF.DATASETS[DSN] = dict(csv=Path(CSV), target_col="dy_scaled", drop_cols=["date", "y_observed", "y"], x_dim=xd, horizon=1, downsample=1)
d = RF.DATASETS[DSN]
def load(mode):
    kw = dict(csv_path=str(d["csv"]), root=str(RF.HERE / "work" / DSN), mode=mode, train_frac=0.7, target_col=d["target_col"], drop_cols=tuple(d["drop_cols"]), horizon=1, N_t=1, downsample=1, standardize=True, double=True)
    X, Y = [], []
    for b in RF.CsvStream(**kw): X.append(b[0].numpy().reshape(-1)); Y.append(b[1].numpy().reshape(-1)[0])
    return np.array(X), np.array(Y)
Xtr, Ytr = load("train"); Xte, Yte = load("eval")
obs = pd.read_csv("/home/user/campaign/data/filter/airq_aoti.csv" if DSN == "airqd" else CSV)["y_observed"].values.astype(bool); N = len(obs); ntr = int(N*0.7); m = obs[ntr+1:ntr+1+len(Yte)]
A = lambda X: np.c_[X, np.ones(len(X))]
def nll(w, X, Y):
    p = A(X).shape[1]; mu = A(X)@w[:p]; lv = np.clip(A(X)@w[p:], -16, 6); return np.mean(0.5*np.log(2*np.pi)+0.5*lv+0.5*(Y-mu)**2/np.exp(lv))
p = Xtr.shape[1]+1
w0 = np.r_[np.linalg.lstsq(A(Xtr), Ytr, rcond=None)[0], np.zeros(p-1), np.log(np.var(Ytr))]
for name, free in [("constant variance", False), ("variance from current hour", True)]:
    f = (lambda w: nll(w, Xtr, Ytr)) if free else (lambda w: nll(np.r_[w[:p], np.zeros(p-1), w[p]], Xtr, Ytr))
    x0 = w0 if free else np.r_[w0[:p], w0[-1]]
    r = minimize(f, x0, method="L-BFGS-B"); w = r.x if free else np.r_[r.x[:p], np.zeros(p-1), r.x[p]]
    mu = A(Xte)@w[:p]; lv = np.clip(A(Xte)@w[p:], -16, 6); e = (Yte-mu)[m]; v = np.exp(lv)[m]
    print(f"{DSN} {name}: test NLL {np.mean(0.5*np.log(2*np.pi*v)+0.5*e**2/v):.3f}, MSE {np.mean(e**2):.4f}")
    if free: print("  corr(predicted SD, |current PM2.5 scaled|) =", round(float(np.corrcoef(np.sqrt(np.exp(lv)), Xte[:, 0])[0, 1]), 2))
