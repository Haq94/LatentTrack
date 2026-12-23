"""Lean per-step LT/DSSM filtering cost: model.predict(h, x, K) then model.update_state(h, x, y), no metric bookkeeping.
Same checkpoints (seed 2300) and cleaned Jena eval stream as bench_step.py; 1 CPU thread."""
import json, sys, time
from pathlib import Path
import torch
torch.set_num_threads(1)
sys.path.insert(0, "/home/user/r3/lt_repo")
from utils.model_builders import build_model_from_cfg
from torch.utils.flop_counter import FlopCounterMode
sys.path.insert(0, "/home/user/campaign/code/lt_faithful")
from run_faithful import FaithfulTrainer, write_configs
N = int(sys.argv[1]); HERE = Path("/home/user/campaign/code/lt_faithful")
cfg_dir = write_configs("jenac", 0, HERE / "configs" / "jenac" / "BENCH_s0")
tr = FaithfulTrainer(config_path=cfg_dir, model_list=["DSSM"], auto_gen=False, save_dir=None, data_set="jenac")
xs, ys = tr.materialize_stream(tr.run_cfgs["DSSM"], T=float("inf"), seed=0, split="eval")
X = xs[:N, 0].float(); Y = ys[:N, 0].float()
out = {}
for ck in ("s2300_LTS", "s2300_LTU", "s2300_DSSM"):
    d = Path("/home/user/r3/ckpt") / ck
    cfg = json.loads((d / "run_cfg.json").read_text().replace("Infinity", "1e999").replace("NaN", "null"))
    m = build_model_from_cfg(cfg); sd = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    m.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}, strict=False); m = m.float().eval()
    for K in (100, 1):
        def run(n):
            h = m.init_state(batch_size=1, device="cpu", double=False).float()
            for t in range(n):
                x = X[t].reshape(1, 1, -1); y = Y[t].reshape(1, -1)
                mu, lv = m.predict(h, x, K=K); h = m.update_state(h, x.reshape(1, -1), y)
        with torch.no_grad():
            run(50); dts = []
            for _ in range(5): t0 = time.perf_counter(); run(N); dts.append(time.perf_counter() - t0)
            dt = min(dts)  # best of 5 to remove scheduling noise
            with FlopCounterMode(display=False) as fc: run(50)
        out[f"{ck} K={K}"] = dict(sec_per_step=dt / N, steps_per_sec=N / dt, flops_per_step=fc.get_total_flops() / 50)
        print(ck, K, f"{dt / N * 1e3:.3f} ms", f"{fc.get_total_flops() / 50 / 1e3:.1f} kFLOP", flush=True)
Path(sys.argv[2] if len(sys.argv) > 2 else "/home/user/r3/lt/r8/bench_lean.json").write_text(json.dumps(out, indent=1))
