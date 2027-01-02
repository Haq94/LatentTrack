"""Rebuild the road, wind, London and Beijing datasets used in the revision (trafficd, windd, londond, airqd).

Raw inputs (Monash Time Series Forecasting Archive, forecastingdata.org; put them in RAW):
  traffic_hourly_dataset.tsf
  wind_farms_minutely_dataset_with_missing_values.tsf
  kdd_cup_2018_dataset_with_missing_values.tsf
The SHA256 of the raw files used for the paper are in RAW_SHA256SUMS; the outputs' are in OUT_SHA256SUMS.

Every dataset: a target series plus neighbours, gaps forward-filled with a 0/1 "missing" column per series,
y_observed = 1 where the target was measured (test scoring uses those hours only), and the target
dy_scaled = change in the target series to the next hour divided by the level's SD on the first 70% (the training split).
Neighbours are chosen on the first 70% only.

usage: python3 -I build_filter_data.py RAW_DIR OUT_DIR
"""
import json, os, sys
import numpy as np, pandas as pd
RAW, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)

def read_tsf(path, every=1):
    S = []; data = False
    with open(path) as f:
        for line in f:
            if not data:
                data = line.startswith("@data"); continue
            p = line.rstrip("\n").split(":"); v = np.array([np.nan if x == "?" else float(x) for x in p[-1].split(",")], dtype=np.float32)
            if every > 1:
                n = len(v)//every*every; v = np.nanmean(v[:n].reshape(-1, every), 1)
            S.append((p[:-1], v))
    return S

def pick(S, k=6):
    """Median-level series as the target, plus the k series most correlated with it on the first 70%."""
    L = np.array([len(v) for _, v in S]); m = int(np.median(L)); idx = [i for i, l in enumerate(L) if l >= m]
    M = np.array([S[i][1][:m] for i in idx]); ok = np.mean(np.isnan(M), 1) < 0.2; idx = [i for i, o in zip(idx, ok) if o]; M = M[ok]
    sd = np.nanstd(M, 1); M = M[sd > 0]; idx = [i for i, s in zip(idx, sd) if s > 0]
    t = int(np.argsort(np.nanmean(M, 1))[len(M)//2])
    Z = (M - np.nanmean(M, 1, keepdims=True))/np.nanstd(M, 1, keepdims=True); Z = np.nan_to_num(Z)
    c = Z[:, :int(0.7*m)] @ Z[t, :int(0.7*m)]; c[t] = -np.inf; nb = list(np.argsort(-c)[:k])
    return M[[t] + nb].T, S[idx[t]][0], m

def write(F, cols, name, meta, sd_ddof=1):
    A = pd.DataFrame(F, columns=cols); miss = A.isna().astype(float).add_suffix("_missing"); obs = (~A[cols[0]].isna()).astype(int); A = A.ffill().bfill()
    N = len(A); ntr = int(0.7*N); sd = float(A[cols[0]][:ntr].std(ddof=sd_ddof))
    out = pd.concat([A, miss], axis=1); out["y"] = A[cols[0]]; out["y_observed"] = obs
    out["dy_scaled"] = np.r_[0.0, np.diff(A[cols[0]].values)]/sd; out.insert(0, "date", np.arange(N))
    path = os.path.join(OUT, name); out.to_csv(path, index=False)
    meta.update(steps=N, level_train_sd=sd, missing_target=float(1-obs.mean()), x_dim=2*len(cols))
    json.dump(meta, open(path.replace(".csv", "_meta.json"), "w"), indent=1); print(path, meta)

# road occupancy (trafficd)
S = read_tsf(os.path.join(RAW, "traffic_hourly_dataset.tsf")); F, name, m = pick(S); del S
write(F, ["target"]+[f"nb{j}" for j in range(1, F.shape[1])], "traffic_hourly_change.csv", dict(target_series=[str(x) for x in name]))
# wind farm power (windd): 10-minute means of the minutely series, then hourly means
S = read_tsf(os.path.join(RAW, "wind_farms_minutely_dataset_with_missing_values.tsf"), every=10); F, name, m = pick(S); del S
F6 = F[:len(F)//6*6].reshape(-1, 6, F.shape[1]).mean(1)
write(F6, ["target"]+[f"nb{j}" for j in range(1, F6.shape[1])], "wind_hourly_change.csv", dict(target_series=[str(x) for x in name]))
# KDD Cup 2018 air quality: London (londond) and Beijing Aotizhongxin (airqd)
txt = open(os.path.join(RAW, "kdd_cup_2018_dataset_with_missing_values.tsf")).read().split("@data")[1].strip().splitlines()
D = {}; B = {}
for line in txt:
    p = line.split(":"); v = np.array([np.nan if x == "?" else float(x) for x in p[5].split(",")])
    if p[1] == "London": D.setdefault(p[2], {})[p[3]] = v
    B[(p[2], p[3])] = v
best = max(D, key=lambda s: (len(D[s]), -np.mean(np.isnan(D[s].get("PM2.5", np.array([np.nan]))))))
ms = [k for k in ["PM2.5", "PM10", "NO2"] if k in D[best]]; L = min(len(D[best][k]) for k in ms)
write(np.c_[[D[best][k][:L] for k in ms]].T, ms, "london_change.csv", dict(station=best))
ms = ["PM2.5", "PM10", "NO2", "CO", "O3", "SO2"]; L = min(len(B[("aotizhongxin_aq", k)]) for k in ms)
write(np.c_[[B[("aotizhongxin_aq", k)][:L] for k in ms]].T, ms, "airq_aoti_change.csv", dict(station="aotizhongxin_aq"), sd_ddof=0)
