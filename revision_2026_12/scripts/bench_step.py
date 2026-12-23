"""Per-step online cost on CPU (1 thread) on the cleaned Jena eval stream.
LT-S, LT-U, DSSM: the paper's checkpoints (seed 2300) run through the paper's own evaluation loop
(Trainer.eval_regression_stateful: predict, then filter on the revealed point; no gradient steps),
with K = 100 latent samples (paper setting) and K = 1.
Online-gradient MLPs: his predictor_template MLP (same width as in ogd.py) predicting then taking one
gradient step per revealed point (SGD or Adam; all weights or the output layer only); Static = predict only.
FLOPs: matrix-multiply FLOPs counted by torch.utils.flop_counter over the timed steps, per step."""
import json, sys, time, math
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
torch.set_num_threads(1)
HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
from run_faithful import FaithfulTrainer, write_configs  # noqa
from models.predictor_template import predictor_template  # noqa
from utils.model_builders import build_model_from_cfg  # noqa
from torch.utils.flop_counter import FlopCounterMode
import ogd as O

N = int(sys.argv[1]) if len(sys.argv) > 1 else 2000
out = {}
cfg_dir = write_configs("jenac", 0, HERE / "configs" / "jenac" / "BENCH_s0")
tr = FaithfulTrainer(config_path=cfg_dir, model_list=["DSSM"], auto_gen=False, save_dir=None, data_set="jenac")
base_cfg = tr.run_cfgs["DSSM"]
xs_te, ys_te = tr.materialize_stream(base_cfg, T=float("inf"), seed=0, split="eval")
X = xs_te[:N, 0].float(); Y = ys_te[:N, 0, 0].float()

def stateful(tag, ck, K):
    cfg = json.loads((Path("/home/user/r3/ckpt") / ck / "run_cfg.json").read_text().replace("Infinity", "1e999").replace("NaN", "null"))
    cfg.update(T_eval=N, K_eval=K, experiment="jenac"); cfg = SimpleNamespace(**cfg)
    sd = torch.load(Path("/home/user/r3/ckpt") / ck / "model.pt", map_location="cpu", weights_only=False)
    net = build_model_from_cfg(vars(cfg)); net.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}, strict=False)
    t = FaithfulTrainer.__new__(FaithfulTrainer); t.exp_name = "jenac"
    with torch.no_grad():
        t0 = time.perf_counter(); t.eval_regression_stateful(net, None, eval_cfg=cfg); dt = time.perf_counter() - t0
        cfg.T_eval = 50
        with FlopCounterMode(display=False) as fc: t.eval_regression_stateful(net, None, eval_cfg=cfg)
    out[tag] = dict(sec_per_step=dt / N, steps_per_sec=N / dt, flops_per_step=fc.get_total_flops() / 50,
                    params=sum(p.numel() for p in net.parameters()), params_updated_per_step=0, K=K)
    print(tag, out[tag], flush=True)

def mlp(tag, din, opt_name, head):
    O.LAGS = din - 13
    H = O.width_for(19701, din); torch.manual_seed(0)
    m = predictor_template(x_dim=din, y_dim=1, hidden_dim=H).float()
    Xd = torch.cat([X, torch.zeros(N, din - 13)], 1) if din > 13 else X
    ps = list(m[-1].parameters()) if head else list(m.parameters())
    if head:
        for q in m[:-1].parameters(): q.requires_grad_(False)  # backward then stops at the output layer
    opt = None if opt_name == "static" else (torch.optim.SGD(ps, lr=1e-3) if opt_name == "sgd" else torch.optim.Adam(ps, lr=1e-3))
    import copy; st = copy.deepcopy(m.state_dict()); dts = []
    for _ in range(5):  # best of 5 from the same starting weights (removes scheduling noise)
        m.load_state_dict(st); o2 = None if opt is None else type(opt)(ps, lr=1e-3)
        t0 = time.perf_counter(); O.run_online(m, o2, Xd, (Y - Y.mean()) / Y.std()); dts.append(time.perf_counter() - t0)
    dt = min(dts)
    with FlopCounterMode(display=False) as fc: O.run_online(m, opt, Xd[:50], ((Y - Y.mean()) / Y.std())[:50])
    out[tag] = dict(sec_per_step=dt / N, steps_per_sec=N / dt, flops_per_step=fc.get_total_flops() / 50,
                    params=sum(p.numel() for p in m.parameters()), params_updated_per_step=0 if opt is None else sum(p.numel() for p in ps))
    print(tag, out[tag], flush=True)

import os
for K in (() if os.environ.get('SKIP_STATEFUL') else (100, 1)):
    stateful(f"LT-Structured K={K}", "s2300_LTS", K); stateful(f"LT-Unstructured K={K}", "s2300_LTU", K); stateful(f"DSSM K={K}", "s2300_DSSM", K)
for din, lab in ((13, "x"), (21, "x+8 lags")):
    mlp(f"Static MLP ({lab})", din, "static", False)
    for o in ("sgd", "adam"):
        for head in (False, True):
            mlp(f"Online {o.upper()} {'output layer' if head else 'all weights'} ({lab})", din, o, head)
Path(sys.argv[2] if len(sys.argv) > 2 else "/home/user/r3/lt/r8/bench.json").write_text(json.dumps(out, indent=1))
