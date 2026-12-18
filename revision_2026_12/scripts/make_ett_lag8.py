"""ETT -> FSNet-style online inputs: original columns plus OTlag0..OTlag7 (OTlag0 = OT_t, OTlagk = OT_{t-k}).
The first 7 rows (incomplete lags) are dropped. run_faithful.py uses x = 6 load series + 8 lags, y = OT_{t+1}.
python3 make_ett_lag8.py ETTh2.csv ETTh2_lag8.csv"""
import sys
import pandas as pd
d = pd.read_csv(sys.argv[1])
for k in range(8):
    d[f"OTlag{k}"] = d["OT"].shift(k)
d = d.iloc[7:].reset_index(drop=True)
d.to_csv(sys.argv[2], index=False)
print(len(d), "rows")
