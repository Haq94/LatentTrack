"""Compare the run configs that the repo's own config generator + Trainer produce today
against the run_cfg.json files saved next to Haq's original Jena checkpoints."""
import sys, json, math, tempfile, os
from pathlib import Path
REPO = Path(sys.argv[1]); sys.path.insert(0, str(REPO)); os.chdir(REPO)
from utils.gen_config_jena_climate import create_jena_climate_config_json
from training.trainer import Trainer
tmp = Path(tempfile.mkdtemp())
cfg_dir = create_jena_climate_config_json(out_dir=str(tmp))
tr = Trainer(config_path=cfg_dir, auto_gen=False, save_dir=None, data_set="jena_climate")
gen = {k: vars(v) if not isinstance(v, dict) else v for k, v in tr.run_cfgs.items()}
IGN = {"run_seed", "seeds", "test_param_count", "total_param_count"}
def norm(v):
    if isinstance(v, float) and math.isnan(v): return "nan"
    return v
folder = {"LTS": "LT_structured", "LTU": "LT_unstructured", "DSSM": "DSSM", "VRNN": "VRNN", "MCDO": "MC-DO", "DeepEns": "DeepEns", "BBB": "BBB"}
print("generated seeds list:", gen["DSSM"]["seeds"])
for f in sys.argv[2:]:
    real = json.loads(Path(f).read_text().replace("NaN", '"nan"').replace("Infinity", "1e999"))
    m = Path(f).parent.name.split("_", 1)[1]; g = gen[folder[m]]
    diffs = []
    for k in sorted(set(real) | set(g)):
        if k in IGN or k.startswith("timing/"): continue
        a, b = norm(real.get(k, "<missing>")), norm(g.get(k, "<missing>"))
        if a != b and not (isinstance(a, (int, float)) and isinstance(b, (int, float)) and float(a) == float(b)): diffs.append((k, a, b))
    print(Path(f).parent.name, "seed", real.get("run_seed"), "IDENTICAL" if not diffs else diffs, "| batch seeds:", real.get("seeds"))
