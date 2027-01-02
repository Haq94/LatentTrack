# Reproducing the LatentTrack adapter revision

Everything here runs on CPU. One command trains and scores one model on one dataset with one seed;
`run_all.sh` runs a whole paper table; `make_tables.py` rebuilds the LaTeX tables from the results.

## 1. Setup

```
git clone <this repo> && cd <repo> && git checkout claude/revision-2026-12-18
python3 -m pip install torch numpy pandas scipy
export LT_ORIG=/path/to/lt_full          # the original LatentTrack code (trainer, models, configs/VRNN.json etc.)
export LT_FILTER_DATA=/path/to/data      # folder with the dataset CSVs below
export LT_ELEC_DATA=/path/to/elec_data   # folder with elec_de_change.csv (Germany) and elec_no2_change.csv
export LT_PED_DATA=/path/to/ped_data     # folder with ped_mel_change.csv (Melbourne, appendix only)
export OMP_NUM_THREADS=1
```

The runners (`revision_2026_12/scripts/filter_train.py`, `rescore_filter.py`) import the original trainer and
model configs from `LT_ORIG` unchanged; all revision code (adapters, ablations, stride-32 state carrying,
scoring) is in `revision_2026_12/scripts/`.

## 2. Data

| Dataset | Name in the code | Builder | Raw source |
|---|---|---|---|
| Road occupancy | `trafficd` | `data/build_filter_data.py` | Monash archive: `traffic_hourly_dataset.tsf` |
| Wind farm power | `windd` | `data/build_filter_data.py` | Monash archive: `wind_farms_minutely_dataset_with_missing_values.tsf` |
| London air quality | `londond` | `data/build_filter_data.py` | Monash archive: `kdd_cup_2018_dataset_with_missing_values.tsf` |
| Beijing air quality | `airqd` | `data/build_filter_data.py` | same KDD Cup 2018 file (station aotizhongxin) |
| Germany electricity price | `elecde` | `data/make_elec_data.py` | ENTSO-E day-ahead prices via Hugging Face `hsilvosa/entsoe-day-ahead` |
| Melbourne pedestrians (appendix) | `pedmel` | `data/make_ped_data.py` | Monash archive: `pedestrian_counts_dataset.tsf` |

```
python3 -I revision_2026_12/reproduce/data/build_filter_data.py RAW_DIR $LT_FILTER_DATA
sha256sum -c revision_2026_12/reproduce/data/OUT_SHA256SUMS   # run inside the output folder
```
`data/RAW_SHA256SUMS` has the hashes of the raw Monash files used; `data/OUT_SHA256SUMS` those of every dataset
CSV used in the paper. `build_filter_data.py` was checked to rebuild the road, wind, London and Beijing CSVs
byte for byte. `make_elec_data.py` starts from `entsoe_dayahead_hourly_2019_2022.csv` (hourly prices of 11 markets,
2019 to 2022, taken from the Hugging Face dataset's day-ahead table); the script that cut that table from the
Hugging Face files was not kept, so check its hash against `OUT_SHA256SUMS`.

Every dataset: the target series plus 6 neighbours chosen on the first 70% only, gaps forward-filled with a 0/1
missing column per series, target = change to the next hour divided by the level's SD on the first 70%.
Split: first 70% training (its last 10% is the validation slice for early stopping), last 30% test.
Test scores use only hours where the target was measured.

## 3. One experiment

```
bash revision_2026_12/reproduce/run.sh DATASET MODEL SEED [OUT]
# e.g. the FiLM adapter on road, seed 0:
bash revision_2026_12/reproduce/run.sh trafficd LT_structured_films 0
```
Settings (the same for every model): state carried between windows with an update every 32 steps
(`--stride_state 32`), 6 warm-up epochs with the original KL warm-up, then early stopping on validation NLL
with patience 10 (`--patience 10`) and a safety cap of 200 extra epochs (`--cap 200`), 100 samples for scoring.
Output: `OUT/DATASET/MODEL/seed_SEED/final_test.json` (training record, `n_params`) and
`calib_test_scored.json` (test NLL, CRPS, MSE, calibration error, coverage). An interrupted run resumes.

## 4. Whole tables

```
bash revision_2026_12/reproduce/run_all.sh main_road 4      # 4 runs at a time
bash revision_2026_12/reproduce/run_all.sh all 8
```
`experiments.tsv` lists every run: table, dataset, model, seed. Seeds are 0, 100, 200, 300, 400.

| Table | What it compares |
|---|---|
| `main_road`, `main_wind`, `main_beijing`, `main_london`, `main_germany` | FiLM adapter against VRNN (and the other sequential models on road and wind) |
| `ablation_road`, `ablation_wind` | one change to the FiLM adapter at a time, each re-matched to VRNN's total parameters |
| `appendix_melbourne` | Melbourne pedestrians |

Model names: `VRNN`, `GRU`, `DSSM`, `LT_structured` (LT-S), `LT_unstructured` (LT-U) are the original models.
`LT_structured_films` and `LT_structured_ad_film` are the same small FiLM adapter (shared predictor 9 units wide,
hypernetwork 16 wide, latent size 8; 20,733 parameters on road against VRNN's 20,794).
`LT_structured_ad_lora1` is the LoRA rank 1 adapter. `LT_structured_abl_*` and `LT_structured_ad_{shift,scale,film_shared,last}`
are the ablations (see `scripts/lt_adapter.py` and `scripts/lt_adapter_kinds.py`).

## 5. Parameter counts and tables

```
python3 revision_2026_12/reproduce/param_counts.py          # counts of every trained model, vs VRNN
python3 revision_2026_12/reproduce/make_tables.py --root OUT --out rev_tables_adapter.tex
python3 revision_2026_12/reproduce/make_ablation_table.py OUT rev_tables_ablation.tex
python3 revision_2026_12/reproduce/make_ablation_table.py OUT rev_tables_ablation_wind.tex windd   # wind ablations, seed 0
python3 revision_2026_12/reproduce/make_main_table.py --root OUT --out rev_table_main.tex   # main-text Table (adapter vs VRNN, one row per dataset)
python3 revision_2026_12/reproduce/make_full_table.py --root OUT --out rev_tables_full.tex    # appendix: full LatentTrack vs the other sequential models, 7 datasets
```
`run_all.sh` runs the four table scripts at the end. `make_tables.py` prints each dataset's per-seed test NLL and the two-sided Mann-Whitney p value against VRNN.
With no `--root` it reads the results committed in `revision_2026_12/results/`.
