"""Per-step cost for the scaling plot (one CPU thread, best of 5 passes over N cleaned-Jena eval steps).
LT-S, LT-U, DSSM (paper checkpoints, seed 2300): model.predict(h, x, K) + model.update_state, K in 1,5,10,25,100.
MLPs (ogd.py's model and run_online): static (predict only) and online SGD with 1,2,4,8 gradient steps per point.
FLOPs: torch.utils.flop_counter over 50 steps."""
import copy, json, sys, time
from pathlib import Path
import torch
torch.set_num_threads(1)
sys.path.insert(0, "/home/user/r3/lt_repo"); sys.path.insert(0, "/home/user/campaign/code/lt_faithful")
from utils.model_builders import build_model_from_cfg
from torch.utils.flop_counter import FlopCounterMode
from run_faithful import FaithfulTrainer, write_configs
from models.predictor_template import predictor_template
import ogd as O
N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
HERE = Path("/home/user/campaign/code/lt_faithful")
tr = FaithfulTrainer(config_path=write_configs("jenac", 0, HERE / "configs/jenac/BENCH_s0"), model_list=["DSSM"], auto_gen=False, save_dir=None, data_set="jenac")
xs, ys = tr.materialize_stream(tr.run_cfgs["DSSM"], T=float("inf"), seed=0, split="eval")
X = xs[:N, 0].float(); Y = ys[:N, 0].float(); out = {}
def best(fn, reps=5):
    fn(50); d = []
    for _ in range(reps): t0 = time.perf_counter(); fn(N); d.append(time.perf_counter() - t0)
    with FlopCounterMode(display=False) as fc: fn(50)
    return min(d) / N, fc.get_total_flops() / 50
for ck in ("s2300_LTS", "s2300_LTU", "s2300_DSSM"):
    d = Path("/home/user/r3/ckpt") / ck
    cfg = json.loads((d / "run_cfg.json").read_text().replace("Infinity", "1e999").replace("NaN", "null"))
    m = build_model_from_cfg(cfg); sd = torch.load(d / "model.pt", map_location="cpu", weights_only=False)
    m.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}, strict=False); m = m.float().eval()
    for K in (1, 5, 10, 25, 100):
        def run(n, K=K):
            h = m.init_state(batch_size=1, device="cpu", double=False).float()
            with torch.no_grad():
                for t in range(n):
                    x = X[t].reshape(1, 1, -1); m.predict(h, x, K=K); h = m.update_state(h, x.reshape(1, -1), Y[t].reshape(1, -1))
        s, f = best(run); out[f"{ck} K={K}"] = dict(sec_per_step=s, flops_per_step=f); print(ck, K, f"{s*1e3:.3f} ms {f/1e3:.1f} kFLOP", flush=True)
O.LAGS = 0; H = O.width_for(19701, 13); torch.manual_seed(0)
m0 = predictor_template(x_dim=13, y_dim=1, hidden_dim=H).float(); st = copy.deepcopy(m0.state_dict()); Ys = (Y - Y.mean()) / Y.std()
def mk(opt):
    m0.load_state_dict(st); return None if opt is None else torch.optim.SGD(m0.parameters(), lr=1e-4)
for k in (0, 1, 2, 4, 8):
    O.INNER = max(k, 1)
    s, f = best(lambda n: O.run_online(m0, mk(None if k == 0 else "sgd"), X[:n], Ys[:n]))
    tag = "Static MLP" if k == 0 else f"Online SGD inner={k}"; out[tag] = dict(sec_per_step=s, flops_per_step=f); print(tag, f"{s*1e3:.3f} ms {f/1e3:.1f} kFLOP", flush=True)
O.INNER = 1
Path(sys.argv[2] if len(sys.argv) > 2 else "/home/user/r3/lt/r9/bench_scaling.json").write_text(json.dumps(out, indent=1))
