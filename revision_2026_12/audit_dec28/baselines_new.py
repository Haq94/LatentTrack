# Test-set baselines (last value, linear, Kalman) for a new dataset, same loader, split, units and measured-hours mask as baseline_calib.py
import sys, json
src = open("/home/user/r3/lt/audit/baseline_calib.py").read()
exec(src.split("\nres = {}")[0])
from pathlib import Path
DS = sys.argv[1]
CSV = {"wind": "/home/user/campaign/data/filter/wind_hourly_change.csv", "traffic": "/home/user/campaign/data/filter/traffic_hourly_change.csv",
       "london": "/home/user/campaign/data/filter/london_change.csv"}[DS]
import pandas as pd
cols = pd.read_csv(CSV, nrows=1).columns.tolist(); xd = len([c for c in cols if c not in ("date", "y_observed", "dy_scaled", "y")])
RF.DATASETS[DS] = dict(csv=Path(CSV), target_col="y", drop_cols=["date", "y_observed", "dy_scaled"], x_dim=xd, horizon=1, downsample=1)
st = RF.target_stats(DS); Xtr, Ytr = load(DS, "train", st); Xte, Yte = load(DS, "eval", st); X = np.r_[Xtr, Xte]; Y = np.r_[Ytr, Yte]; n = len(Ytr)
obs = pd.read_csv(CSV)["y_observed"].values.astype(bool); N = len(obs); ntr = int(N*0.7); mask = obs[ntr+1: ntr+1+len(Yte)]
prev = np.r_[np.nan, Y[:-1]]; d = Y-prev; r = {}
r["last value"] = cal(d[n:][mask], np.sqrt(np.nanmean(d[1:n]**2)))
A = np.c_[X, prev, np.ones(len(Y))]; w = np.linalg.lstsq(A[1:n], Y[1:n], rcond=None)[0]
r["linear"] = cal((Y[n:]-A[n:]@w)[mask], np.std(Y[1:n]-A[1:n]@w))
m = SARIMAX(Y[:n], exog=X[:n], order=(2,1,1)).fit(disp=False, maxiter=300); pr = m.apply(Y, exog=X, refit=False).get_prediction(start=n, end=len(Y)-1)
r["kalman"] = cal((Y[n:]-pr.predicted_mean)[mask], np.sqrt(pr.var_pred_mean[mask]))
r["_info"] = dict(x_dim=xd, n_train=int(n), n_test=int(len(Yte)), measured_test=int(mask.sum()), y_stats=[float(v) for v in st])
print(DS, json.dumps(r), flush=True); json.dump(r, open(f"/home/user/r3/lt/audit/baselines_{DS}.json", "w"), indent=1)
