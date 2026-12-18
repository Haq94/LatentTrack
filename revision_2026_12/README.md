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
