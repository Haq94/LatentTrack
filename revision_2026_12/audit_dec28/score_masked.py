# Rescore runs on hours whose target was measured (as the baselines are scored): air quality and wind farm power
import numpy as np, pandas as pd, glob, json, sys
CSV = {"airq": "/home/user/campaign/data/filter/airq_aoti.csv", "windd": "/home/user/campaign/data/filter/wind_hourly_change.csv", "trafficd": "/home/user/campaign/data/filter/traffic_hourly_change.csv", "londond": "/home/user/campaign/data/filter/london_change.csv"}
R = "/home/claude/latenttrack/revision_2026_12/results/r13_filter"
for pre, csv in CSV.items():
    obs = pd.read_csv(csv)["y_observed"].values.astype(bool); N = len(obs); ntr = int(N*0.7)
    for f in sorted(glob.glob(R+f"/{pre}*/*/seed_*/test_series.npz")):
        z = np.load(f); n = len(z["nll"]); m = obs[ntr+1:ntr+1+n]
        nll, mse = z["nll"][m], z["mse"][m]; q = np.quantile(nll, 0.99, method="higher")
        print(f.replace(R+"/","").replace("/test_series.npz",""), "measured hours %d of %d: test NLL %.3f (trim %.3f), MSE %.4f" % (m.sum(), n, nll.mean(), nll[nll <= q].mean(), mse.mean()))
