"""Build the Electricity (UCI ElectricityLoadDiagrams, LSTNet release) one-step datasets
used in the round-4 LT experiments.

Source: https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/electricity/electricity.txt.gz
(26304 hourly rows x 321 clients, kW, starting 2012-01-01 00:00).

For a target client c: x = the 6 clients most correlated with c (Pearson, on the first
TRAIN_FRAC of rows) plus the current load of c (y_now); y is the load of c, which the LT data loader
shifts by horizon=1, so the model predicts the next hour's load from this hour's inputs.
All loads are divided by 100 (units of 100 kW).
Usage: python3 make_elec.py electricity.txt.gz CLIENT out.csv
"""
import sys
import numpy as np, pandas as pd

TRAIN_FRAC = float(sys.argv[4]) if len(sys.argv) > 4 else 0.7
raw = np.loadtxt(sys.argv[1], delimiter=",")
c = int(sys.argv[2])
n_tr = int(TRAIN_FRAC * len(raw))
corr = np.corrcoef(raw[:n_tr].T)[c]
corr[c] = -np.inf
nb = [int(i) for i in np.argsort(-corr)[:6]]
X = raw / 100.0
dates = pd.date_range("2012-01-01", periods=len(raw), freq="h")
df = pd.DataFrame({f"c{i}": X[:, i] for i in nb})
df.insert(0, "date", dates.strftime("%Y-%m-%d %H:%M:%S"))
df["y_now"] = X[:, c]
df["y"] = X[:, c]  # target column; the loader shifts it by horizon=1 (one hour ahead)
df.to_csv(sys.argv[3], index=False)
print("client", c, "neighbours", nb)
