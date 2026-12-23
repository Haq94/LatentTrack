"""Is LT's memory doing the work? Inference-only rescoring of the paper's checkpoints on cleaned Jena.
modes:
  normal : paper evaluation unchanged.
  zreset : LT-Structured only. In the one-step predictive the previous latent z_{t-1} is drawn from N(0, I)
           instead of q(z_{t-1} | h_{t-1}); the summary state h_{t-1} still enters the transition.
  hreset : the predictive at every step uses the initial state h_0 instead of h_{t-1} (no memory at all;
           the model sees only the current covariates). The filter itself keeps running.
Also reports the gain of the trained transition: largest singular value of the z_{t-1} -> mean block.
Run from the repo root:  python revision_2026_12/scripts/reset_check.py --model LT_structured --seeds 600,0"""
import argparse, json, os, sys, time
from pathlib import Path
from types import SimpleNamespace
import numpy as np, torch
REPO = Path(__file__).resolve().parents[2]; sys.path.insert(0, str(REPO)); os.chdir(REPO)
torch.set_num_threads(1)
import reproduce_jena as RJ  # noqa: E402
import data.jena_climate as jc  # noqa: E402
_oi = jc.JenaClimate.__iter__
def _ci(self):
    m = torch.as_tensor(self.train_stats.mean); s = torch.as_tensor(self.train_stats.std)
    for b in _oi(self):
        X = b[0]; bad = (X * s + m) <= RJ.SENTINEL
        if bad.any(): X = torch.where(bad, (0 - m) / s, X).to(X.dtype)
        yield (X,) + tuple(b[1:])
jc.JenaClimate.__iter__ = _ci
from training.trainer import Trainer  # noqa: E402
from utils.model_builders import build_model_from_cfg  # noqa: E402

def trim(x): q = np.quantile(x, 0.99, method="higher"); return float(x[x <= q].mean())

def transition_gain(net):
    if not getattr(net, "structured", False): return None
    W = None
    for mod in net.transition.modules():
        if isinstance(mod, torch.nn.Linear) and mod.in_features == net.h_dim + net.z_dim: W = mod.weight; break
    if W is None: return None
    A = W[: net.z_dim, net.h_dim:]  # mean rows, z_prev columns
    return float(torch.linalg.svdvals(A.detach().float())[0])

def empirical_gain(net, cfg, n_steps=2000, every=10):
    """Median over evaluation steps of the largest singular value of d mean(z_t) / d z_{t-1}, at the filtered
    summary state and the posterior mean of z_{t-1} (equals the linear gain for the paper's head)."""
    if not getattr(net, "structured", False): return None
    tr = Trainer.__new__(Trainer); tr.exp_name = cfg.experiment
    ds = tr._make_dataset(cfg, split="eval", T=float("inf"), seed=int(cfg.seed_eval))
    dt = next(net.parameters()).dtype; h = net.init_state(batch_size=1, device="cpu", double=bool(cfg.double)).to(dt); g = []
    for t, b in enumerate(ds):
        if t >= n_steps: break
        x = torch.as_tensor(b[0]).to(dt).reshape(1, -1); y = torch.as_tensor(b[1]).to(dt).reshape(1, -1)
        if t % every == 0 and t > 0:
            hb = h.squeeze(0).detach(); z0 = net.posterior_dist(hb).loc.detach()
            J = torch.autograd.functional.jacobian(lambda z: net.transition(hb, z)[0], z0).reshape(net.z_dim, net.z_dim)
            g.append(float(torch.linalg.svdvals(J.float())[0]))
        with torch.no_grad(): h = net.update_state(h, x, y)
    return float(np.median(g))

def score(net, cfg, mode):
    orig_pred, orig_post = net.predict, net.posterior_dist
    if mode == "zreset":
        def pred(h_prev, x_t, K=1):
            def prior(h):
                loc = torch.zeros(h.shape[-2] if h.dim() == 3 else h.shape[0], net.z_dim, dtype=h.dtype)
                return torch.distributions.Normal(loc, torch.ones_like(loc))
            net.posterior_dist = prior
            try: return orig_pred(h_prev, x_t, K=K)
            finally: net.posterior_dist = orig_post
        net.predict = pred
    elif mode == "hreset":
        def pred(h_prev, x_t, K=1):
            return orig_pred(torch.zeros_like(h_prev), x_t, K=K)  # init_state is zeros (GRUSummarizer.init_state)
        net.predict = pred
    tr = Trainer.__new__(Trainer); tr.exp_name = cfg.experiment
    torch.manual_seed(int(cfg.seed_eval)); np.random.seed(int(cfg.seed_eval))
    with torch.no_grad(): o = tr.eval_regression_stateful(net, None, eval_cfg=cfg)
    net.predict = orig_pred
    nll = np.asarray(o["series__nll_pt"]).reshape(len(o["series__nll_pt"]), -1).mean(1)
    mse = np.asarray(o["series__mse_pt"]).reshape(len(o["series__mse_pt"]), -1).mean(1)
    return dict(nll_trim=trim(nll), nll_mean=float(nll.mean()), nll_med=float(np.median(nll)), mse_trim=trim(mse), mse_mean=float(mse.mean()), mse_med=float(np.median(mse)))

if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--seeds", default="600")
    ap.add_argument("--ckpt_root", default="checkpoints/jena_climate"); ap.add_argument("--tag", default="paper")
    ap.add_argument("--out", default="revision_2026_12/results/r9_reset")
    ap.add_argument("--gated", action="store_true", help="checkpoints use richer_transition.GatedResidualTransition")
    a = ap.parse_args()
    if a.gated:
        sys.path.insert(0, str(REPO / "revision_2026_12" / "richer_transition")); import transition; transition.install()
    base = RJ.generated_run_cfgs()[a.model]; out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f = out / f"{a.tag}_{a.model}.json"; res = json.loads(f.read_text()) if f.exists() else {}
    modes = ["normal", "zreset", "hreset"] if a.model == "LT_structured" else ["normal", "hreset"]
    for s in [int(v) for v in a.seeds.split(",")]:
        cfg = dict(base); cfg["run_seed"] = s; cfg = SimpleNamespace(**cfg)
        ck = Path(a.ckpt_root) / f"seed_{s}" / a.model / "model.pt"
        sd = torch.load(ck, map_location="cpu", weights_only=False)
        net = build_model_from_cfg(vars(cfg)); net.load_state_dict({k.replace("_orig_mod.", ""): v for k, v in sd["model_state"].items()}, strict=True)
        if cfg.double: net = net.double()
        net.eval()
        if f"{s}_gain" not in res and getattr(net, "structured", False):
            res[f"{s}_gain"] = {"linear_gain": transition_gain(net) if not a.gated else None, "empirical_gain": empirical_gain(net, cfg)}
            f.write_text(json.dumps(res, indent=1)); print("GAIN", a.model, s, res[f"{s}_gain"], flush=True)
        for mode in modes:
            key = f"{s}_{mode}"
            if key in res: continue
            t0 = time.time(); r = score(net, cfg, mode); r.update(seed=s, mode=mode, gain=transition_gain(net), sec=time.time() - t0)
            res[key] = r; f.write_text(json.dumps(res, indent=1)); print("RESET", a.model, key, json.dumps(r), flush=True)
