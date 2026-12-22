# LatentTrack Experiments

## Reproducing the Jena Climate results (reviewers start here)

All Jena Climate numbers, tables and figures in the paper come from one script:

```bash
pip install torch numpy scipy matplotlib
python reproduce_jena.py --stage eval --workers 4   # score the 175 shipped checkpoints (about 1 h on 4 CPU cores)
python reproduce_jena.py --stage report             # tables + figures -> results/jena_climate_report/
python reproduce_jena.py --stage check-configs      # rebuilt configs vs the saved original run configs
python reproduce_jena.py --stage train              # optional: retrain all 25 seeds x 7 models (GPU advised)
```

- `checkpoints/jena_climate/` holds the original checkpoints, 25 seeds x 7
  models (47 MB, checksums in `MANIFEST.sha256`).
- `eval` applies the documented input cleaning: the `-9999` error code in the two
  wind-speed inputs (18 and 20 raw records, all in the evaluation split) is set to
  0 before standardisation. `--no-clean` gives the original submission's numbers.
- `report` writes the representative-seed table, the 25-seed summary, Figure 5
  and the single-seed figures under the paper's file names
  (`figure_map.json` lists the source of each).
- `train` is the same code path as the original `legacy/main.py --exp
  jena_climate`; see `revision_2026_12/results/r7_reproduce/equivalence.md`
  for what was checked.

This repository contains the training and evaluation pipeline for **LatentTrack** and baseline models used in sequential forecasting and uncertainty experiments.

The workflow is intentionally split into **three stages**:

1. **Training & evaluation** (`legacy/main.py`, now run through `reproduce_jena.py`)
2. **Multi-seed aggregation & representative seed selection** (`gen_multi_seed_figs.py`)
3. **Single-seed visualization** (`gen_single_seed_figs.py`)

This separation keeps training reproducible, comparisons fair across seeds, and figures consistent with the paper.

---

## Repository Workflow Overview

