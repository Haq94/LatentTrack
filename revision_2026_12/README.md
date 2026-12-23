# LatentTrack revision experiments (Dec 2026)

Added on a separate branch. Nothing in the original code, configs, checkpoints or
paper results was changed. All runs were on CPU. Scripts use absolute paths from
the machine they ran on; adjust paths before rerunning.

## 1. Jena Climate: reproduction of the paper's seed-2300 numbers

`scripts/eval_ckpt.py` loads the original seed-2300 checkpoints and run_cfg.json
files (LT-S, LT-U, DSSM) and runs the repo's own `eval_regression_stateful`.
Metrics follow the paper protocol: per-seed temporal mean, upper-tail 1% trimmed
mean and median of the per-step NLL and MSE over all 21,027 eval steps.

| Model | NLL mean / trim / median | MSE mean / trim / median |
|---|---|---|
| LT-S (reproduced) | 6.79 / 2.442 / 2.329 | 9490 / 6.306 / 1.971 |
| LT-S (paper) | 6.29 / 2.44 / 2.33 | 10095.7 / 6.32 / 1.98 |
| LT-U (reproduced) | 1.1e10 / 2.730 / 2.619 | 16148 / 16.24 / 4.757 |
| LT-U (paper) | 1.22e10 / 2.73 / 2.62 | 16978.1 / 16.26 / 4.68 |
| DSSM (reproduced) | 2.97 / 2.874 / 2.948 | 69.68 / 45.293 / 15.328 |
| DSSM (paper) | 2.97 / 2.87 / 2.95 | 69.68 / 45.29 / 15.38 |

Trimmed and median values match. The untrimmed means differ slightly because
they are dominated by the single anomalous step (t=8199); the remaining gap is
most likely sampling noise in the stochastic eval on a different machine. Full output: `results/jena_repro_s2300.txt`.

Reviewer risk: a persistence forecast (predict the last revealed target) gets
MSE mean 1.008, trimmed 0.836, median 0.240 on the same Jena eval split.

## 2. Second dataset: ETTh2 (oil temperature, hourly)

The Dec 17 ETTh2 runs differed from the Jena pipeline in four ways: a
standardised target (Jena uses raw), 24 epochs (Jena uses 6), eight engineered
lags of OT in x (Jena instead has Tpot, the current temperature) and a strong
train/eval shift in ETTh2 (OT train mean 28.8, eval mean 21.5).

`etth2` = literal Jena pipeline (x = 6 loads, raw y, 6 epochs = 288 updates vs
1152 on Jena). `etth2c` = Jena-matched inputs (x = 6 loads + current OT, like
Tpot), raw y. Tables are median across 5 seeds [min, max].

At the literal settings no model trains (predictions stay near 0, trimmed MSE
420 to 560 for LT-S, LT-U and DSSM). With Jena-matched inputs and an
update-matched budget (24 epochs, warm-up 575):

| Model | NLL trim | MSE trim | MSE median |
|---|---|---|---|
| LT-S | 3.86 [3.03, 3.94] | 21.9 [12.9, 29.2] | 9.83 |
| LT-U | 3.75 | 14.0 [9.0, 29.6] | 5.52 |
| DSSM | 3.62 | 189 [161, 243] | 61.9 |
| OGD-SGD (same x) | 3.30 | 1.78 | 0.437 |
| OGD-Adam (same x) | 4.57 | 3.04 | 0.885 |
| Static MLP (same x) | 3.63 | 3.78 | 2.54 |
| Persistence | | 1.45 | 0.434 |

Files: `results/r3_etth2/*_table.txt`, `results/r3_etth2/robust_*.json`
(per-seed values and rank-1 shares). `ETTh2_cur.csv` is the public ETTh2 file
with an added OT_now column.

### Target-scaling ablation (same Jena-matched inputs, y standardised with train-split stats)

Metrics converted back to raw units. Median across 5 seeds [min, max]:

| Model | NLL trim | MSE trim | MSE median |
|---|---|---|---|
| LT-S | 3.23 [2.84, 3.53] | 26.0 [15.9, 47.7] | 11.1 |
| LT-U | 2.74 [2.32, 3.24] | 13.9 [5.5, 25.4] | 5.61 |
| DSSM | 2.93 [2.59, 3.26] | 12.0 [9.1, 22.3] | 7.09 |

Standardising the target leaves LT almost unchanged but fixes DSSM (trimmed
MSE 189 -> 12). With a standardised target LT-U has the best NLL of the three
stateful models and LT-U and DSSM are close on MSE; LT-S is behind. So the large
LT-over-DSSM margin on raw ETTh2 comes from DSSM's sensitivity to target scale,
and the Dec 17 DSSM-first ordering came from target standardisation (plus OT
lags), not from a bug in the original code. Online gradient baselines and
persistence beat all three stateful models in both settings.

## 3. Third dataset: Electricity (round 4)

Data: the public LSTNet release of UCI ElectricityLoadDiagrams (321 clients,
hourly kW, 2012 to 2014). Target client 140 (median client by mean load).
x = the 6 clients most correlated with it on the first 70% of rows, plus its
current load (the Tpot analogue); target = its load one hour ahead; units of
100 kW. Build with `scripts/make_elec.py electricity.txt.gz 140 elec_c140.csv`
(checked to reproduce the file used here exactly). Train/eval shift is milder
than ETTh2 (0.27 train sd vs 0.64).

Same Jena pipeline and raw target, budget matched to Jena (16 epochs x 72
updates = 1152 updates, warm-up 575), 5 seeds (0, 100, 200, 300, 400).
Median across seeds [min, max]:

| Model | NLL mean | NLL trim | NLL median | MSE mean | MSE trim | MSE median |
|---|---|---|---|---|---|---|
| LT-S | 1.22 [1.18, 3.95] | 1.16 [1.12, 1.77] | 1.04 | 0.650 | 0.557 [0.491, 2.01] | 0.257 |
| LT-U | 1.34 | 1.29 | 1.19 | 0.787 | 0.683 [0.476, 1.09] | 0.332 |
| DSSM | 1.48 | 1.38 [1.36, 1.47] | 0.774 | 0.816 | 0.729 [0.557, 0.882] | 0.236 |
| OGD-SGD (same x) | 1.78 | 1.37 | 0.464 | 0.408 | 0.350 | 0.139 |
| OGD-Adam (same x) | 2.41 | 1.83 | 0.438 | 0.388 | 0.329 | 0.110 |
| Static MLP (same x) | 1.01 | 0.931 | 0.692 | 0.430 | 0.376 | 0.181 |
| Persistence | | | | 0.487 | 0.422 | 0.137 |

Against DSSM, LT-S is better on the mean and trimmed metrics (the paper's
headline metrics) for both NLL and MSE; DSSM is better on the medians. Two LT-S
seeds (300, 400) are much worse on every metric (trimmed MSE 2.0 and 1.7); the
other three give trimmed MSE 0.49 to 0.56 and trimmed NLL 1.12 to 1.16. Against the simple
references, LT does not win here: the online gradient baselines, the static
MLP and persistence all have lower MSE, and the static MLP has the lowest
trimmed NLL.

Files: `results/r4_elec/elec140_ep16_table.txt`, `robust_elec140_*.json`
(per-seed values, rank-1 shares), `elec140_runs/*/summary.json`.

### Second Electricity client 112 (PARTIAL, stopped early)

Client 112 (75th percentile by mean load; build with `scripts/make_elec.py electricity.txt.gz 112`;
values in this run's CSV were scaled to 100 kW units). Only 4 of the planned 15 runs finished before
the work was paused: LT-S seed 0, LT-U seed 0, DSSM seeds 0 and 100. No online gradient baselines yet.
On seed 0, trimmed MSE is LT-U 4.47, LT-S 8.01, DSSM 13.7 (persistence 3.58); trimmed NLL LT-U 2.24,
DSSM 2.65, LT-S 2.81. One seed is not enough to draw conclusions. Files:
`results/r4_elec/elec112_PARTIAL_table.txt`, `elec112_runs_PARTIAL/`.
Not yet run: the remaining 11 client-112 runs, client-112 baselines, and a target-standardisation
ablation on client 140 (script `logs/r3/run7.sh` on the work machine, not started).

## 4. Uncertainty scores and probabilistic persistence (round 5)

`scripts/agg_unc.py` adds CRPS (Gaussian with the predictive mean and total variance), 90% interval
coverage and width, and a probabilistic persistence baseline: mean = last revealed target, variance =
mean squared one-step persistence error over earlier steps (causal, no training data). On Jena
(seed 2300, the paper's own checkpoints and evaluation code, no retraining) it scores trimmed NLL 1.34
and trimmed CRPS 0.50, against 2.44 and 1.48 for LT-Structured. Tables:
`results/r5_uncertainty/uncertainty_tables.txt`.

## 5. Multi-step forecasting (round 5, evaluation only)

`scripts/forecast_eval.py`: from the filtered state at each forecast origin, K=100 sample paths run
forward with no new observations; each path predicts, draws a target from its own predictive and
updates its own state with that draw. Covariates are held at the last available values. Horizons 1, 6
and 24 steps (hours); origins every 5 steps so all hours of the day are covered. Jena uses the paper's
seed-2300 checkpoints; Electricity client 140 uses the 5 seeds above. `scripts/fc_score.py` adds a
random walk and a same-hour-yesterday (seasonal naive) baseline with causally estimated variance,
and the static MLP and online-gradient models with covariates held fixed. Tables:
`results/r5_forecast/forecast_tables.txt`.

Trimmed NLL (median across seeds):

| Data, horizon | LT-S | LT-U | DSSM | Random walk | Seasonal naive | Static MLP |
|---|---|---|---|---|---|---|
| Jena, 1 h | 2.44 | 2.73 | 2.87 | 1.34 | 2.58 | |
| Jena, 6 h | 3.03 | 3.11 | 4.14 | 2.80 | 2.58 | |
| Jena, 24 h | 2.87 | 3.05 | 4.36 | 2.58 | 2.58 | |
| Electricity, 1 h | 1.15 | 1.29 | 1.36 | 0.97 | 1.09 | 0.92 |
| Electricity, 6 h | 3.65 | 3.57 | 6.98 | 2.30 | 1.09 | 6.52 |
| Electricity, 24 h | 1.25 | 1.30 | 1.18 | 1.12 | 1.12 | 1.46 |

LT-Structured beats DSSM at every horizon on Jena and at 1 h and 6 h on Electricity, but the naive
baselines are better than every learned model at every horizon on Jena and at 1 h and 6 h on
Electricity. At 6 h on Electricity the learned models' 90% intervals cover only 31 to 48% of targets.

Check of the 6-hour Electricity result (no bug found): the load has a strong daily cycle (hourly means
3.7 to 8.4), so the value 6 hours ahead differs from the current one by 2.0 on average, while the value
24 hours ahead is back near it (0.51, the same as 1 hour ahead). The random walk and the static MLP,
which use no rollout, show the same 6-hour dip. For LT-S, the rollout forecast is almost identical to
reusing the one-step forecast (trimmed MSE 5.26 vs 5.24 on seed 0), and its predictive variance does not
grow with horizon (median 0.92 at 1, 6 and 24 hours), which is why 90% coverage falls to 46% at 6 hours.

### Forecasting redone with LT's own h-step predictive

`forecast_eval.py --mode latent` (default now) uses the model's predictive with no observations:
p(y_{s+h-1} | data to s-1) = E over z_{s-1} ~ q(z | h_{s-1}), then z_s, ..., z_{s+h-1} drawn from the
transition p(z_i | h_{s-1}, z_{i-1}) with h held fixed (it changes only with observations), of
N(y; f_theta(z_{s+h-1})(x_s)); Monte Carlo with K=100. LT-Unstructured and DSSM draw z from a prior
p(z | h_{s-1}) with no dependence on the previous z, so with no observations their h-step predictive
equals the one-step one. Result: the variance still does not grow with h, because the learned
LT-Structured transition forgets the previous latent almost at once (on the seed-2300 Jena checkpoint,
the singular values of its mean map in z are 0.01 to 0.22). Scores (`results/r5_forecast_latent`) are
within MC noise of the earlier rollout.

## 6. Inference-only gating on the Jena checkpoints (5 seeds: 1700, 2000, 2100, 2300, 2400)

Superseded by section 7: the spike comes from a sensor error code in the inputs, which is now removed in the data, so gating is not used in the paper. Kept for the record.

The Jena mean-NLL spike comes from three consecutive hours where a wind-speed sensor in the inputs
reads -9999 (standardised value about -6,500). `gating_eval.py` replays the paper's evaluation
exactly (no-gate rerun reproduces the paper) and adds:
- standard innovation gating (skip the state update when (y - mean)^2 / var > 6.63 or 10.83): does not
  help, because the spike happens in the predictions at the bad steps, before the target is seen;
  skipping updates also degrades the filter (seed 2300, LT-S trimmed NLL 2.44 -> 4.97).
- input gating: any standardised covariate with |x| > 20 is replaced by its last accepted value
  (triggers on exactly those 3 steps). Median over 5 seeds:

| Model | NLL mean, no gate -> gated | NLL trim | MSE mean, no gate -> gated | MSE trim |
|---|---|---|---|---|
| LT-S | 5.97 -> 2.57 | 2.55 -> 2.55 | 10,060 -> 10.4 | 9.43 -> 9.42 |
| LT-U | 14.6 -> 2.67 | 2.65 -> 2.65 | 33,520 -> 7.83 | 6.29 -> 6.28 |
| DSSM | 3.04 -> 3.01 | 2.94 -> 2.94 | 66.1 -> 51.4 | 46.9 -> 46.9 |

With the same input gate applied to every model, LT-S and LT-U beat DSSM on the untrimmed means as
well as the trimmed and median statistics.

## 7. Jena with the sensor error code removed: all 25 seeds (Dec 22)

The two wind-speed inputs (`wv (m/s)`, `max. wv (m/s)`) contain the error code
-9999 in 18 and 20 raw records, all in the evaluation split (hourly steps
8199 to 8201); no training record has it. These values are set to 0 before
standardisation (training statistics unchanged), and the paper's 175
checkpoints (25 seeds x 7 models) are re-scored with the repo's evaluation code.
No retraining. Script: `reproduce_jena.py` in the repo root.

25-seed summary (median over seeds of per-seed statistics; full table in
`results/r7_jena_clean_25/jena25_summary.txt`):

| Model | NLL trim | MSE trim | CRPS trim | Cov90 | runs with peak NLL > 1e6 |
|---|---|---|---|---|---|
| LT-Structured | 2.48 | 6.29 | 1.63 | 0.969 | 0 of 25 |
| LT-Unstructured | 2.58 | 6.22 | 1.80 | 0.974 | 0 of 25 |
| DSSM | 3.01 | 54.2 | 3.61 | 0.927 | 0 of 25 |
| VRNN | 3.54 | 94.4 | 5.39 | 0.978 | 0 of 25 |
| MC-Dropout | 12.4 | 111 | 7.45 | 0.408 | 0 of 25 |
| Deep Ensembles | 33.5 | 142 | 8.84 | 0.298 | 0 of 25 |
| BBB | 17.4 | 124 | 8.16 | 0.302 | 0 of 25 |
| Static MLP (3 seeds) | 1.48 | 0.932 | 0.547 | 0.813 | |
| Online SGD MLP (3 seeds) | 1.56 | 0.745 | 0.474 | 0.746 | |
| Online Adam MLP (3 seeds) | 2.94 | 1.02 | 0.592 | 0.559 | |
| Gaussian persistence | 1.34 | 0.836 | 0.503 | 0.907 | |

- For every one of the 25 seeds, an LT variant has the best value among the
  paper's 7 models in all 8 columns of the paper's table (mean, trimmed mean,
  median, trimmed median of NLL and MSE).
- No run of any model has a peak NLL above 1e6 (the original submission had
  3, 1, 9 and 9 of 25 for LT-S, LT-U, VRNN and DSSM).
- Representative seed (paper rule: LT-Structured run with temporal mean NLL
  closest to the median over seeds) is now seed 100.
- The MLP baselines (scripts/ogd.py, `--ds jenac --lags 0`, same 13 inputs) and
  persistence beat all of the paper's models on MSE and NLL. Those MLPs
  standardise the target; the paper's models use the raw target.

Files: `results/r7_jena_clean_25/` (summary, per-run scalars, all per-seed
temporal tables, the representative-seed table, regenerated figures under the
paper's names, multi-seed tables from `utils/gen_multi_seed_figs.py`, MLP
summaries). The multi-step forecast table (section 5) is still on the raw
inputs of seed 2300.

Reviewer package: `checkpoints/jena_climate/` (all 175 checkpoints, 47 MB,
SHA-256 manifest), `reproduce_jena.py` (train / eval / report /
check-configs), `legacy/main.py` (the original launcher, unchanged). What was
checked about equivalence with the original runs:
`results/r7_reproduce/equivalence.md`.

## 8. Online-gradient margins and per-step cost on cleaned Jena (Dec 23)

Online-gradient and static MLPs (`scripts/ogd.py`, his predictor_template width-matched to about 19.7k weights) on the
cleaned Jena stream (`jenac`), against the 25-seed LT/DSSM checkpoints of section 7. Medians across seeds, upper 1% trim.
Summaries: `results/r8_cost_ogd/ogd_variants.json` (from `scripts/ogd_variants.py`), per-run `ogd_jenac_summaries/`.

| Model | Seeds | NLL trim | MSE trim | ms/step (1 thread) | kFLOP/step | Weights updated/step |
|---|---|---|---|---|---|---|
| LT-Structured (K=100; K=1) | 25 | 2.48 | 6.29 | 0.94; 0.37 | 1026; 40 | 0 (filter state) |
| LT-Unstructured (K=100; K=1) | 25 | 2.58 | 6.22 | 0.48; 0.40 | 966; 41 | 0 |
| DSSM (K=100; K=1) | 25 | 3.01 | 54.2 | 0.63; 0.17 | 385; 40 | 0 |
| Static MLP | 5 | 1.48 | 0.96 | 0.04 | 39 | 0 |
| Online SGD, all weights | 5 | 1.55 | 0.75 | 0.64 | 113 | 19,670 |
| Online SGD, output layer | 3 | 1.53 | 0.75 | 0.62 | 39 | 266 |
| Online Adam, all weights | 5 | 2.92 | 1.02 | 1.24 | 113 | 19,670 |
| Online Adam, output layer | 3 | 3.58 | 0.80 | 0.61 | 39 | 266 |
| Online SGD, 8 lags | 3 | 1.35 | 0.46 | 0.65 | 111 | 19,586 |
| Online Adam, 8 lags | 3 | 2.81 | 0.56 | 1.14 | 111 | 19,586 |

- Worst online-SGD / static seed beats the best of 25 LT-Structured seeds on trimmed NLL (1.57 vs 1.77) and trimmed MSE (0.99 vs 1.71).
- Raw (unstandardised) target for the MLPs, 3 seeds: trimmed MSE 0.80 (SGD), 0.93 (Adam), 1.00 (static): target scaling is not the cause.
- Cost: `scripts/bench_lean.py` (LT/DSSM: `predict(h, x, K)` + `update_state`, paper checkpoints seed 2300) and
  `scripts/bench_step.py` (MLPs: predict + one gradient step), best of 5 passes over 2,000 steps; FLOPs from
  `torch.utils.flop_counter`. Wall time at these sizes is mostly framework overhead. Online gradient is not cheaper than LT.
- Multi-step forecast table rerun on cleaned inputs (`scripts/forecast_eval.py --clean`): `forecast_clean_jena.json`; trimmed NLL within 0.01 of the raw-input run.
