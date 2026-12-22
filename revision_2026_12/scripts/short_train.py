"""Short re-run of the original training path (repo Trainer, configs from the repo's config generator)
for one seed/model, cut to the first N updates, to compare its logged losses with Haq's saved trace.
Only T (training stream length), epochs and T_eval are shortened; everything else is the generated config."""
import sys, os, tempfile, json
from pathlib import Path
import numpy as np
REPO = Path(sys.argv[1]); model = sys.argv[2]; seeds = [int(s) for s in sys.argv[3].split(",")]; T = int(sys.argv[4]); out = Path(sys.argv[5])
sys.path.insert(0, str(REPO)); os.chdir(REPO)
from utils.gen_config_jena_climate import create_jena_climate_config_json
from training.trainer import Trainer
cfg_dir = create_jena_climate_config_json(out_dir=tempfile.mkdtemp())
tr = Trainer(config_path=cfg_dir, model_list=[model], auto_gen=False, save_dir=str(out), data_set="jena_climate")
c = tr.run_cfgs[model]
c.seeds = seeds; c.epochs = 1; c.T = T; c.T_eval = 50
tr.train()
