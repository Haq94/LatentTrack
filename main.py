# main.py

from __future__ import annotations
import argparse
from typing import Optional

from training.trainer import Trainer
from utils.gen_config_e1_synthetic import create_synthetic_e1_config_json
from utils.gen_config_jena_climate import create_jena_climate_config_json

# ----------------------------- Synthetic E1 Experiments -----------------------------

def synthetic_e1_exp(metric_path: Optional[str] = None):
    if metric_path is None:
        # 1) write configs
        cfg_dir = create_synthetic_e1_config_json(
            out_dir="configs/e1_synthetic",
        )

        # 2) train
        trainer = Trainer(
            config_path=cfg_dir,
            model_list=["LT_structured", "LT_unstructured", "VRNN", "DSSM", "MC-DO", "BBB", "DeepEns"],
            auto_gen=False,             # configs already written
            save_dir="results",
            data_set="synthetic_e1",              # let common.json control name OR set here
        )
        out = trainer.train()
    else:
        # Load metrics from metric_path
        pass

    # 3) figures (call your figure generator)
    # from utils.gen_figs import make_all_figs_e1
    # make_all_figs_e1(results_root=Path("results") / "E1_main_run")  # example

# ----------------------------- Jena Climate Experiments -----------------------------

def jena_climate_exp(metric_path: Optional[str] = None) -> Path:
    if metric_path is None:
        cfg_dir = create_jena_climate_config_json(
            out_dir="configs/jena_climate",
        )

        trainer = Trainer(
            config_path=cfg_dir,
            auto_gen=False,
            save_dir="results",
            data_set="jena_climate",  
        )
        out = trainer.train()
    else:
        # Load metrics from metric_path
        pass


# ----------------------------- Jena Climate Ablation Experiments -----------------------------

def jena_climate_ablation_latent_dim():
    pass

def jena_climate_ablation_hidden_dim():
    pass

def jena_climate_ablation_kl_warmup():
    pass


# ----------------------------- Experiment Runner ------------------------------------

def run():
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["synthetic_e1", "jena_climate", "all"], default="all")
    args = p.parse_args()

    if args.exp in ("jena_climate", "all"):
        jena_climate_exp()
    if args.exp in ("e1_synthetic", "all"):
        synthetic_e1_exp()
    # if args.exp in ("jena_climate", "all"):
    #     jena_climate_exp()

    print('Experiment complete')

if __name__ == "__main__":
    run()
