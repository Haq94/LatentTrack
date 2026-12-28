"""Per-step test-time cost of LT-Structured, LT-Unstructured, VRNN and DSSM on the same CPU (1 thread, float32):
one step = model.predict(h, x, K) then model.update_state(h, x, y), on the cleaned Jena eval stream, no metric bookkeeping.
Continued-training checkpoints (best) of one seed. Reported per model and K: ms per step (best of 5 runs of N steps),
steps per second, FLOPs per step (torch FlopCounterMode), parameter count, state size, peak resident memory of the process.
usage (repo root): python revision_2026_12/scripts/bench_all.py <model> <N> <out.json>
"""
import json, os, resource, sys, tempfile, time
from pathlib import Path
import numpy as np, torch
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO)); os.chdir(REPO)
torch.set_num_threads(1)
import training.trainer as T  # noqa: E402
from utils.gen_config_jena_climate import create_jena_climate_config_json  # noqa: E402
from torch.utils.flop_counter import FlopCounterMode  # noqa: E402
model, N, outp = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]); seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
tr = T.Trainer(config_path=create_jena_climate_config_json(out_dir=tempfile.mkdtemp()), auto_gen=False, save_dir=None, data_set="jena_climate")
cfg = tr.run_cfgs[model]; cfg.use_amp = False; cfg.use_compile = False
xs, ys = tr.materialize_stream(cfg, T=float("inf"), seed=0, split="eval")
X = xs[:N + 50, 0].float(); Y = ys[:N + 50, 0].float()
sd = torch.load(f"revision_2026_12/results/r10_continued/{model}/seed_{seed}/model_best.pt", map_location="cpu", weights_only=False)
m = T.build_model_from_cfg(vars(cfg)); m.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}, strict=True)
m = m.float().eval()
h0 = m.init_state(batch_size=1, device="cpu", double=False).float()
res = dict(model=model, params=int(sum(p.numel() for p in m.parameters())), state_size=int(h0.numel()), N=N)
def run(n, K):
    h = h0
    for t in range(n):
        x = X[t].reshape(1, 1, -1); y = Y[t].reshape(1, -1)
        mu, lv = m.predict(h, x, K=K); h = m.update_state(h, x.reshape(1, -1), y, K=1, double=False)
with torch.no_grad():
    for K in (100, 10, 1):
        run(50, K); dts = []
        for _ in range(5): t0 = time.perf_counter(); run(N, K); dts.append(time.perf_counter() - t0)
        with FlopCounterMode(display=False) as fc: run(50, K)
        dt = min(dts); res[f"K{K}"] = dict(ms_per_step=dt / N * 1e3, steps_per_sec=N / dt, flops_per_step=fc.get_total_flops() / 50)
res["peak_rss_MB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
outp.parent.mkdir(parents=True, exist_ok=True); outp.write_text(json.dumps(res, indent=1)); print(json.dumps(res))
