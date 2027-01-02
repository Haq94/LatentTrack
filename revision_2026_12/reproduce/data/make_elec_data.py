# Builds the two electricity price datasets in the same format as the other LT revision datasets (wind, road, London).
# Source: ENTSO-E day-ahead prices (EUR/MWh), hourly, 2019-01-01 to 2022-12-31 UTC, from the Hugging Face copy
# hsilvosa/entsoe-day-ahead (already reduced to data/entsoe_dayahead_hourly_2019_2022.csv).
# Target market + its 6 neighbouring markets (bordering bidding zones, fixed by geography, not picked on the data).
# Gaps forward-filled; a 0/1 column per market says the hour was missing; y_observed marks measured target hours.
# Target: change in the target price to the next hour, divided by the price level's SD on the first 70% (training split).
# usage: python make_elec_data.py   (writes data/elec_de_change.csv, data/elec_no2_change.csv and their _meta.json)
import json, os
import numpy as np, pandas as pd
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
P = pd.read_csv(os.path.join(D, "entsoe_dayahead_hourly_2019_2022.csv"), index_col=0)
SETS = {"elec_de_change": ["DE_LU", "FR", "NL", "BE", "AT", "CH", "DK_1"],
        "elec_no2_change": ["NO_2", "NO_1", "NO_5", "NO_3", "DK_1", "NL", "DE_LU"]}
for name, zones in SETS.items():
    A = P[zones].copy(); A.columns = ["target"] + [f"nb{j}" for j in range(1, len(zones))]
    miss = A.isna().astype(float).add_suffix("_missing"); obs = (~A["target"].isna()).astype(int); A = A.ffill().bfill()
    N = len(A); ntr = int(0.7 * N); sd = float(A["target"][:ntr].std())
    out = pd.concat([A.reset_index(drop=True), miss.reset_index(drop=True)], axis=1)
    out["y"] = A["target"].values; out["y_observed"] = obs.values
    out["dy_scaled"] = np.r_[0.0, np.diff(A["target"].values)] / sd; out.insert(0, "date", np.arange(N))
    out.to_csv(os.path.join(D, name + ".csv"), index=False)
    nfit = int(0.9 * ntr); dy = np.diff(A["target"].values)
    meta = dict(zones=zones, steps=N, start=str(P.index[0]), end=str(P.index[-1]), test_starts=str(P.index[ntr]), level_train_sd=sd,
                missing_target=float(1 - obs.mean()), level_mean_fit=float(A["target"][:nfit].mean()), level_mean_test=float(A["target"][ntr:].mean()),
                change_sd_fit=float(dy[:nfit - 1].std()), change_sd_test=float(dy[ntr - 1:].std()))
    json.dump(meta, open(os.path.join(D, name + "_meta.json"), "w"), indent=1)
    print(name, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in meta.items()}))
