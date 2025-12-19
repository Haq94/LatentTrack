# main.py
from __future__ import annotations
import json
from types import SimpleNamespace
from pathlib import Path

from training.trainer import Trainer

def load_json(path: str | Path) -> dict:
    with open(path, "r") as f:
        return json.load(f)

def run_one(cfg_path: str):
    cfg = load_json(cfg_path)
    args = SimpleNamespace(**cfg)
    out = Trainer(args).train()

    print("\n=== DONE ===")
    print("model:", getattr(args, "model", getattr(args, "model_name", "??")))
    print("train logs:", out.logs)
    print("test:", out.test_metrics)
    print("ckpt:", out.ckpt_path)

if __name__ == "__main__":
    # point this at whichever config you want while debugging in VSCode
    run_one("configs/bbb.json")
