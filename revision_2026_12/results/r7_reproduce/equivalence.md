# Is `reproduce_jena.py` equivalent to the original runs?

The original Jena checkpoints were made with `main.py --exp jena_climate` (now
`legacy/main.py`), in two batches (seeds 1700, 1800, 2000, 2100, 2200, 2300,
2400; then 0 to 1600 and 1900). Nothing was retrained for this check.

## Confirmed identical

1. **Code.** The repo's `training/trainer.py`, `utils/gen_config_jena_climate.py`
   and `main.py` are byte-identical (apart from Windows line endings) to the
   copies in the author's synced working folder on Google Drive.
2. **Training calls.** `reproduce_jena.py --stage train` makes the same two calls
   as `legacy/main.py::jena_climate_exp` (config generator, then
   `Trainer(config_path, auto_gen=False, save_dir="results",
   data_set="jena_climate").train()`). Its only addition is optional
   `--seeds`/`--models` filters, which default to everything.
3. **Configs, seeds, data split, preprocessing.** For 41 original `run_cfg.json`
   files (all 7 models of seeds 0, 1700, 1900, 2000, 2300, plus LT-S, LT-U, DSSM
   of 2100 and 2400; both batches), every field of the config rebuilt from the
   config generator plus the seed equals the saved one. That covers split_frac
   0.7, downsample 6, horizon 6, windows and strides, epochs, learning rate,
   beta schedule, K, AMP and compile settings, model sizes and seed_eval. The
   only differing fields are ones the trainer adds after building the config:
   the batch's seed list, timing, and parameter counts. Output:
   `cfg_equiv.txt`, and `python reproduce_jena.py --stage check-configs`.
4. **Batch independence.** Each run calls `_seed_all(seed)` before building its
   model. A short CPU re-run (first 100 updates of MC-DO, first 26 updates of
   LT-Structured, seed 2300) gives bit-identical loss traces whether seed 2300
   runs alone or in a batch with seed 1700 (`cpu_rerun_trace_*`). So running all
   25 seeds in one go gives each seed the same run as its original batch.
5. **Evaluation.** The eval stage reproduces the earlier per-checkpoint scores
   exactly (test_metrics.npz arrays identical for the run checked), and its
   tables match the author's own single-seed code
   (`utils/gen_single_seed_figs.py`) on the representative seed.

## Not confirmed

- **Bit-identical training losses against the original runs.** The originals
  ran on a CUDA GPU with bf16 autocast and torch.compile, and MC-Dropout and
  LT draw random numbers from the CUDA generator. On CPU the first logged loss
  differs by 4% (MC-DO, step 25: 3.16 vs 3.29) and 5% (LT-S, step 25: 115.6 vs
  121.5), and the traces diverge after that. Checking this needs a GPU like the
  original one: `scripts/short_train.py` runs the comparison, and the original
  traces are included (`original_trace_*`).
- **run_cfg.json for the other 134 runs** was not copied; the 41 checked cover
  both batches and all 7 models, and the config generator has no seed-specific
  fields.
