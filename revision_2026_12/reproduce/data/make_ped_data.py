# Builds the Melbourne pedestrian dataset (pedmel) in the same format as the electricity / wind / road / London datasets.
# Source: Monash forecasting archive, pedestrian_counts_dataset.tsf (City of Melbourne sensors, hourly counts, 2009-05 to 2020-04-30),
# from Hugging Face Monash-University/monash_tsf data/pedestrian_counts_dataset.zip.
# Window: the last 35,064 hours (4 years, same length as the electricity sets), ending 2020-04-30 15:00 (the COVID lockdown starts late March 2020).
# Target: T9, the longest-running sensor. Inputs: T9 plus the 6 other sensors with the most measured hours in the window (ties: longer series),
# chosen on coverage only (the archive gives no sensor locations), not on results.
# Gaps forward-filled; a 0/1 column per sensor marks missing hours; y_observed marks measured target hours.
# Target: change in the T9 count to the next hour, divided by the count level's SD on the first 70% (training split).
# usage: python3 -I make_ped_data.py <path to pedestrian_counts_dataset.tsf> <out dir>
import json, os, sys
import numpy as np, pandas as pd
src, D = sys.argv[1], sys.argv[2]
S = {}; attrs = []; data = False
for line in open(src, encoding="latin-1"):
    line = line.strip()
    if not line or line.startswith("#"): continue
    if not data:
        if line.lower().startswith("@attribute"): attrs.append(line.split()[1])
        elif line.lower().startswith("@data"): data = True
        continue
    name, ts, vals = line.split(":", 2)
    t0 = pd.Timestamp(ts.split()[0] + " " + ts.split()[1].replace("-", ":"))
    v = np.array([np.nan if x == "?" else float(x) for x in vals.split(",")])
    S[name] = pd.Series(v, index=pd.date_range(t0.floor("h"), periods=len(v), freq="h"))
end = S["T9"].index[-1]; idx = pd.date_range(end=end, periods=35064, freq="h")
cov = {k: s.reindex(idx).notna().sum() for k, s in S.items() if k != "T9"}
nb = sorted(cov, key=lambda k: (-cov[k], -len(S[k])))[:6]; zones = ["T9"] + nb
# v2 (Dec 30): end the window at the last hour where all 7 chosen sensors report. In v1 one sensor (T26) stopped 69 hours
# before the end; its missing flag never occurred in training, so standardising it (train SD floored at 1e-6) fed inputs of ~1e6.
end = min(S[k].index[-1] for k in zones); idx = pd.date_range(end=end, periods=35064, freq="h")
A = pd.DataFrame({k: S[k].reindex(idx) for k in zones}); A.columns = ["target"] + [f"nb{j}" for j in range(1, 7)]
miss = A.isna().astype(float).add_suffix("_missing"); obs = (~A["target"].isna()).astype(int); A = A.ffill().bfill()
N = len(A); ntr = int(0.7 * N); sd = float(A["target"][:ntr].std())
out = pd.concat([A.reset_index(drop=True), miss.reset_index(drop=True)], axis=1)
out["y"] = A["target"].values; out["y_observed"] = obs.values
out["dy_scaled"] = np.r_[0.0, np.diff(A["target"].values)] / sd; out.insert(0, "date", np.arange(N))
os.makedirs(D, exist_ok=True); out.to_csv(os.path.join(D, "ped_mel_change.csv"), index=False)
nfit = int(0.9 * ntr); dy = np.diff(A["target"].values)
meta = dict(sensors=zones, window_coverage={k: int(cov[k]) for k in nb}, steps=N, start=str(idx[0]), end=str(idx[-1]), test_starts=str(idx[ntr]),
            level_train_sd=sd, missing_target=float(1 - obs.mean()), missing_any=float(miss.values.mean()),
            level_mean_fit=float(A["target"][:nfit].mean()), level_mean_test=float(A["target"][ntr:].mean()),
            change_sd_fit=float(dy[:nfit - 1].std()), change_sd_test=float(dy[ntr - 1:].std()))
json.dump(meta, open(os.path.join(D, "ped_mel_change_meta.json"), "w"), indent=1)
print(json.dumps(meta, indent=1))
