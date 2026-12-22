# Jena Climate checkpoints: 25 seeds x 7 models

Layout: `seed_<s>/<model>/model.pt`, the same layout the trainer writes to
`results/jena_climate/`. Seeds 0, 100, ..., 2400; models LT_structured,
LT_unstructured, DSSM, VRNN, MC-DO, DeepEns, BBB. 175 files, 47 MB.

Provenance: these are the original checkpoints behind the paper, trained in two
batches with `main.py --exp jena_climate` (now `legacy/main.py`) on a GPU in
January 2026:

- batch of 7 seeds: 1700, 1800, 2000, 2100, 2200, 2300, 2400
- batch of 18 seeds: 0 to 1600 in steps of 100, and 1900

Each run reseeds at its start (`_seed_all(seed)` before the model is built), so a
seed's run does not depend on which batch it was in.

`run_cfg.json` is included where the original file was copied (41 runs: all 7
models of seeds 0, 1700, 1900, 2000, 2300, and LT_structured, LT_unstructured,
DSSM of seeds 2100 and 2400). `reproduce_jena.py` rebuilds every run config from
`utils/gen_config_jena_climate.py` plus the seed; `python reproduce_jena.py
--stage check-configs` compares the rebuilt configs with these 41 files. All 41
are identical except for three kinds of field the trainer adds after the config
is built: the batch's seed list, timing, and parameter counts.

Integrity: `grep -v "^#" MANIFEST.sha256 | sha256sum -c` from this folder.
