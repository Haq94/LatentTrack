# Wind farm power, hourly (the gate's 1 h series): target farm = median-level farm, plus the 6 farms most correlated with it
# on the first 70% only (same pick() as gate3.py). Gaps forward-filled, a 0/1 column per farm says the hour was missing.
# Target: change in the target farm's power to the next hour, divided by the level's training SD (same as airqd).
import numpy as np, pandas as pd, json
src = open("/home/user/r3/lt/gate/gate3.py").read()
exec(src.split("\nres = []")[0])
S = read_tsf("/home/user/campaign/data/monash/raw/wind_farms_minutely_dataset_with_missing_values.tsf", every=10)
F, name, m = pick(S); del S
F6 = F[:len(F)//6*6].reshape(-1, 6, F.shape[1]).mean(1)       # exactly the gate's hourly series
cols = ["target"] + [f"nb{j}" for j in range(1, F6.shape[1])]
A = pd.DataFrame(F6, columns=cols); miss = A.isna().astype(float).add_suffix("_missing")
obs = (~A["target"].isna()).astype(int); A = A.ffill().bfill()
N = len(A); ntr = int(0.7*N); sd = float(A["target"][:ntr].std())
out = pd.concat([A, miss], axis=1); out["y"] = A["target"]; out["y_observed"] = obs
out["dy_scaled"] = np.r_[0.0, np.diff(A["target"].values)]/sd; out.insert(0, "date", np.arange(N))
out.to_csv("/home/user/campaign/data/filter/wind_hourly_change.csv", index=False)
json.dump(dict(target_series=[str(x) for x in name], steps=N, level_train_sd=sd, missing_target=float(1-obs.mean())), open("/home/user/campaign/data/filter/wind_hourly_change_meta.json", "w"), indent=1)
print(name, N, sd, 1-obs.mean(), out.shape)
