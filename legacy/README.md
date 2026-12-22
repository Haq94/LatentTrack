# Legacy launch script

`main.py` is the script that produced the paper's Jena Climate checkpoints, moved
here unchanged. It was run as `python main.py --exp jena_climate`, which writes
the configs with `utils/gen_config_jena_climate.py` and trains every model for
every seed listed in `common.json`. The 25 seeds were trained in two batches, at
different times, with the seed list in the config generator set to the batch
(see `checkpoints/jena_climate/README.md`). The config generator in the repo now
lists all 25 seeds.

Use `reproduce_jena.py` in the repo root instead: its `train` stage makes the same
two calls as `jena_climate_exp()` below, then `eval` and `report` produce the
paper's Jena tables and figures. To run this file as it was, run it from the repo
root: `PYTHONPATH=. python legacy/main.py --exp jena_climate`.
