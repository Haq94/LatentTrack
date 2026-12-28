# Road occupancy (hourly, median-level sensor + 6 most correlated on the first 70%, same pick() as gate3.py) and
# London air quality (station picked as in gate3.py; PM2.5, PM10, NO2). Gaps forward-filled with a 0/1 missing column each.
# Target: change in the target series to the next hour, divided by the level's training SD (same as airqd and windd).
import numpy as np, pandas as pd, json
src = open("/home/user/r3/lt/gate/gate3.py").read(); exec(src.split("\nres = []")[0])
def write(F, cols, path, meta):
    A = pd.DataFrame(F, columns=cols); miss = A.isna().astype(float).add_suffix("_missing"); obs = (~A[cols[0]].isna()).astype(int); A = A.ffill().bfill()
    N = len(A); ntr = int(0.7*N); sd = float(A[cols[0]][:ntr].std())
    out = pd.concat([A, miss], axis=1); out["y"] = A[cols[0]]; out["y_observed"] = obs
    out["dy_scaled"] = np.r_[0.0, np.diff(A[cols[0]].values)]/sd; out.insert(0, "date", np.arange(N)); out.to_csv(path, index=False)
    meta.update(steps=N, level_train_sd=sd, missing_target=float(1-obs.mean()), x_dim=2*len(cols)); json.dump(meta, open(path.replace(".csv", "_meta.json"), "w"), indent=1); print(path, meta)
S = read_tsf("/home/user/campaign/data/monash/raw/traffic_hourly_dataset.tsf"); F, name, m = pick(S); del S
write(F, ["target"]+[f"nb{j}" for j in range(1, F.shape[1])], "/home/user/campaign/data/filter/traffic_hourly_change.csv", dict(target_series=[str(x) for x in name]))
txt = open("/home/user/campaign/data/kdd2018/raw/kdd_cup_2018_dataset_with_missing_values.tsf").read().split("@data")[1].strip().splitlines(); D = {}
for line in txt:
    p = line.split(":")
    if p[1] == "London": D.setdefault(p[2], {})[p[3]] = np.array([np.nan if v == "?" else float(v) for v in p[5].split(",")])
best = max(D, key=lambda s: (len(D[s]), -np.mean(np.isnan(D[s].get("PM2.5", np.array([np.nan]))))))
ms = [k for k in ["PM2.5", "PM10", "NO2"] if k in D[best]]; L = min(len(D[best][k]) for k in ms); F = np.c_[[D[best][k][:L] for k in ms]].T
write(F, ms, "/home/user/campaign/data/filter/london_change.csv", dict(station=best))
