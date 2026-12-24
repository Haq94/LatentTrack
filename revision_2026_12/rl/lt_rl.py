"""LatentTrack as the belief state of a recurrent PPO agent on partially observed control.

Tasks (gymnasium, velocities hidden so memory is needed):
  CartPole-P : CartPole-v1, agent sees [cart position, pole angle]
  Acrobot-P  : Acrobot-v1, agent sees [cos/sin of both joint angles]
Memories (all trained end to end by the PPO loss, same rollout and update settings):
  lt        : LatentTrack-Structured from the paper's code (Enc + GRUSummarizer + posterior, transition and
              hypernetwork heads, unchanged). It filters the observation stream: x_t = (o_{t-1}, a_{t-1}),
              y_t = o_t, and is also trained with its own ELBO (next-observation NLL + KL to the transition).
              Policy input = h_t (LT's filter state; q(z_t | h_t) is a function of h_t). Feeding the mean and
              log-std of q as extra inputs stopped PPO from learning, and a weight of 0.1 on the ELBO did too,
              so the default joint weight is 0.01 (--aux) for lt and gru_pred.
  gru, lstm : recurrent cell on the same input (o_{t-1}, a_{t-1}, o_t); policy input = hidden state.
  gru_pred  : GRU plus a Gaussian next-observation head trained with the same NLL weight as LT's ELBO
              (control: does LT help only because of the extra prediction loss?).
  stack     : MLP on the last 4 observations and actions (no recurrence).
Uncertainty: LT's one-step predictive variance of o_t given everything before it (K samples of z,
total variance = mean aleatoric + variance of means), logged at evaluation with clean, noisy and dropped
observations.
"""
import argparse, json, math, sys, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
import gymnasium as gym

LT_REPO = None
for p in (Path(__file__).resolve().parents[2], Path("/home/user/r3/lt_repo")):
    if (p / "models" / "latenttrack.py").exists(): LT_REPO = p; break
sys.path.insert(0, str(LT_REPO))
from models.latenttrack import LatentTrack, LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX  # noqa: E402
from models.predictor_template import predictor_template  # noqa: E402

DETACH = False  # --lt_detach: the policy does not backpropagate into LT, which learns only from its own ELBO
FEAT = "hz"  # policy input from LT: "hz" = [h, mean and log-std of q(z|h)], "h" = h only (--lt_feat)
TASKS = {"CartPole-P": ("CartPole-v1", [0, 2]), "Acrobot-P": ("Acrobot-v1", [0, 1, 2, 3])}


class Hide(gym.ObservationWrapper):
    def __init__(self, env, keep):
        super().__init__(env); self.keep = keep
        # fixed scaling so every observed dimension is O(1): CartPole position / 2.4, angle / 0.21; Acrobot cos/sin already O(1)
        self.scale = np.array({(0, 2): [2.4, 0.21]}.get(tuple(keep), [1.0] * len(keep)), dtype=np.float32)
        lo, hi = env.observation_space.low[keep], env.observation_space.high[keep]
        self.observation_space = gym.spaces.Box(lo, hi, dtype=np.float32)
    def observation(self, o): return (o[self.keep] / self.scale).astype(np.float32)


def make_env(task, seed, i):
    name, keep = TASKS[task]
    def thunk():
        e = Hide(gym.make(name), keep); e = gym.wrappers.RecordEpisodeStatistics(e)
        e.reset(seed=seed * 1000 + i); e.action_space.seed(seed * 1000 + i); return e
    return thunk


# ---------------- memories ----------------
class RNNMem(nn.Module):
    def __init__(self, din, H, kind, obs_dim):
        super().__init__(); self.kind = kind; self.H = H
        self.cell = nn.GRUCell(din, H) if kind in ("gru", "gru_pred") else nn.LSTMCell(din, H)
        self.out_dim = H
        if kind == "gru_pred": self.pred = nn.Sequential(nn.Linear(H + din - obs_dim, 64), nn.ReLU(), nn.Linear(64, 2 * obs_dim))
    def init(self, B): return torch.zeros(B, self.H) if self.kind != "lstm" else torch.zeros(B, 2 * self.H)
    def step(self, s, inp, o_t, x_t):
        """s: state after t-1; returns (features_t, state_t, aux loss per sample, predictive var per sample)."""
        aux = torch.zeros(inp.shape[0]); pv = torch.full((inp.shape[0],), float("nan"))
        if self.kind == "gru_pred":  # predict o_t from (h_{t-1}, x_t) before seeing it
            mu, lv = self.pred(torch.cat([s, x_t], -1)).chunk(2, -1); lv = lv.clamp(-10, 10)
            aux = 0.5 * (lv + (o_t - mu) ** 2 / lv.exp() + math.log(2 * math.pi)).sum(-1); pv = lv.exp().mean(-1).detach()
        if self.kind == "lstm":
            h, c = self.cell(inp, s.chunk(2, -1)); s2 = torch.cat([h, c], -1); return h, s2, aux, pv
        h = self.cell(inp, s); return h, h, aux, pv


class LTMem(nn.Module):
    """Paper's LatentTrack-Structured modules, stepped per sample so episode resets can be masked."""
    def __init__(self, x_dim, y_dim, H, z_dim=8, pred_hidden=32, enc_dim=16, K_unc=16):
        super().__init__()
        self.lt = LatentTrack(h_dim=H, x_dim=x_dim, y_dim=y_dim, z_dim=z_dim, hyper_hidden_dim=32, enc_dim=enc_dim,
                              structured=True, predictor=predictor_template(x_dim, y_dim, pred_hidden))
        self.H = H; self.z_dim = z_dim; self.K_unc = K_unc; self.feat = FEAT; self.out_dim = H if FEAT == "h" else H + 2 * z_dim
    def init(self, B): return torch.zeros(B, self.H)
    def _head(self, x, theta):
        mu, lv = self.lt._apply_lt_full(x, theta); return mu, lv.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
    def step(self, s, inp, o_t, x_t, want_unc=False):
        lt = self.lt; h_prev = s.unsqueeze(0)
        h = lt.summ(h_prev, lt.enc(x_t, o_t)); q = lt.posterior_dist(h.squeeze(0)); qm1 = lt.posterior_dist(s)
        z = q.rsample(); mu, lv = self._head(x_t, lt.hyper(z))
        nll = 0.5 * (lv + (o_t - mu) ** 2 / lv.exp() + math.log(2 * math.pi)).sum(-1)
        p_t = lt.transition_dist(s, qm1.rsample())
        kl = torch.distributions.kl.kl_divergence(q, p_t).sum(-1)
        pv = torch.full((x_t.shape[0],), float("nan"))
        if want_unc:  # one-step predictive of o_t from h_{t-1} (before o_t is seen), as in LatentTrack.predict
            with torch.no_grad():
                K = self.K_unc; B = x_t.shape[0]
                zp = qm1.sample((K,)).reshape(K * B, -1); hk = s.unsqueeze(0).expand(K, B, -1).reshape(K * B, -1)
                mt, lvt = lt.transition(hk, zp); zt = mt + torch.exp(0.5 * lvt.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)) * torch.randn_like(mt)
                m_k, lv_k = self._head(x_t.repeat(K, 1), lt.hyper(zt)); m_k = m_k.view(K, B, -1); v_k = lv_k.exp().view(K, B, -1)
                pv = (v_k.mean(0) + m_k.var(0, unbiased=False)).mean(-1)
        if DETACH: h_pol = h.squeeze(0).detach()
        else: h_pol = h.squeeze(0)
        feat = h_pol if self.feat == "h" else torch.cat([h.squeeze(0), q.loc, torch.log(q.scale)], -1)
        return feat, h.squeeze(0), nll + kl, pv


class StackMem(nn.Module):
    def __init__(self, din, n=4):
        super().__init__(); self.n = n; self.din = din; self.out_dim = 64
        self.net = nn.Sequential(nn.Linear(n * din, 64), nn.Tanh())
    def init(self, B): return torch.zeros(B, self.n * self.din)
    def step(self, s, inp, o_t, x_t):
        s2 = torch.cat([s[:, self.din:], inp], -1)
        return self.net(s2), s2, torch.zeros(inp.shape[0]), torch.full((inp.shape[0],), float("nan"))


class Agent(nn.Module):
    def __init__(self, kind, obs_dim, n_act, H=64):
        super().__init__(); self.kind = kind; self.obs_dim = obs_dim; self.n_act = n_act
        din = 2 * obs_dim + n_act; x_dim = obs_dim + n_act
        self.mem = LTMem(x_dim, obs_dim, H) if kind == "lt" else StackMem(din) if kind == "stack" else RNNMem(din, H, kind, obs_dim)
        f = self.mem.out_dim
        self.pi = nn.Sequential(nn.Linear(f, 64), nn.Tanh(), nn.Linear(64, n_act))
        self.v = nn.Sequential(nn.Linear(f, 64), nn.Tanh(), nn.Linear(64, 1))
        for head, g in ((self.pi, 0.01), (self.v, 1.0)):  # standard PPO initialisation of the heads
            for i, l in enumerate([m for m in head if isinstance(m, nn.Linear)]):
                nn.init.orthogonal_(l.weight, g if i == 1 else math.sqrt(2)); nn.init.zeros_(l.bias)
    def step(self, s, o_prev, a_prev, o_t, done_prev, want_unc=False):
        """done_prev: 1 where o_t is the first observation of a new episode (memory reset)."""
        m = (1 - done_prev).unsqueeze(-1)
        s = s * m; o_prev = o_prev * m; ap = F.one_hot(a_prev, self.n_act).float() * m
        x_t = torch.cat([o_prev, ap], -1); inp = torch.cat([x_t, o_t], -1)
        if self.kind == "lt": feat, s2, aux, pv = self.mem.step(s, inp, o_t, x_t, want_unc)
        else: feat, s2, aux, pv = self.mem.step(s, inp, o_t, x_t)
        return self.pi(feat), self.v(feat).squeeze(-1), s2, aux, pv


def evaluate(agent, task, seed, episodes=20, noise=0.0, drop=0.0):
    """Greedy-free (sampled) evaluation; noise: Gaussian std in units of each observed dim's spread; drop: prob. an observation is zeroed."""
    name, keep = TASKS[task]; env = Hide(gym.make(name), keep); rng = np.random.default_rng(seed + 77)
    scale = np.array([0.4, 0.5] if task == "CartPole-P" else [0.5] * 4, dtype=np.float32)  # noise std per observed dim, in scaled units
    rets, pvs, pv_clean_steps = [], [], []
    with torch.no_grad():
        for ep in range(episodes):
            o, _ = env.reset(seed=10_000 + seed * 100 + ep); s = agent.mem.init(1)
            op = torch.zeros(1, agent.obs_dim); ap = torch.zeros(1, dtype=torch.long); dn = torch.ones(1); R = 0.0; done = False
            while not done:
                ob = o.copy()
                if noise > 0: ob = ob + rng.normal(0, noise, ob.shape).astype(np.float32) * scale
                if drop > 0 and rng.random() < drop: ob = np.zeros_like(ob)
                ot = torch.as_tensor(ob).unsqueeze(0)
                logits, _, s, _, pv = agent.step(s, op, ap, ot, dn, want_unc=True)
                a = torch.distributions.Categorical(logits=logits).sample()
                o, r, term, trunc, _ = env.step(int(a)); R += r; done = term or trunc
                op, ap, dn = ot, a, torch.zeros(1); pvs.append(float(pv))
            rets.append(R)
    return float(np.mean(rets)), float(np.nanmean(pvs)) if not all(math.isnan(v) for v in pvs) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="CartPole-P", choices=list(TASKS)); ap.add_argument("--mem", default="lt", choices=["lt", "gru", "lstm", "gru_pred", "stack"])
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--steps", type=int, default=300_000)
    ap.add_argument("--envs", type=int, default=8); ap.add_argument("--T", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--aux", type=float, default=0.01, help="weight of the prediction loss (lt, gru_pred)")
    ap.add_argument("--epochs", type=int, default=4); ap.add_argument("--mb_envs", type=int, default=2)
    ap.add_argument("--out", default="/home/user/r3/lt/rl/runs"); ap.add_argument("--eval_every", type=int, default=25)
    ap.add_argument("--lt_feat", default="h", choices=["hz", "h"])
    ap.add_argument("--lt_detach", action="store_true")
    a = ap.parse_args()
    global FEAT, DETACH; FEAT = a.lt_feat; DETACH = a.lt_detach
    torch.set_num_threads(1); torch.manual_seed(a.seed); np.random.seed(a.seed)
    out = Path(a.out) / f"{a.task}_{a.mem}_s{a.seed}"; out.mkdir(parents=True, exist_ok=True)
    envs = gym.vector.SyncVectorEnv([make_env(a.task, a.seed, i) for i in range(a.envs)], autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    obs_dim = envs.single_observation_space.shape[0]; n_act = envs.single_action_space.n
    agent = Agent(a.mem, obs_dim, n_act); opt = torch.optim.Adam(agent.parameters(), lr=a.lr, eps=1e-5)
    nparams = sum(p.numel() for p in agent.parameters())
    gamma, lam, clip, ent_c, vf_c = 0.99, 0.95, 0.2, 0.01, 0.5
    o, _ = envs.reset(seed=a.seed * 1000)
    o = torch.as_tensor(o); op = torch.zeros_like(o); apv = torch.zeros(a.envs, dtype=torch.long); dn = torch.ones(a.envs)
    s = agent.mem.init(a.envs); n_upd = a.steps // (a.envs * a.T); log = []; ep_returns = []; t0 = time.time()
    for u in range(1, n_upd + 1):
        for g in opt.param_groups: g["lr"] = a.lr * (1 - (u - 1) / n_upd)
        s0 = s.clone(); B = {k: [] for k in ("op", "ap", "o", "dn", "a", "lp", "v", "r", "d")}
        with torch.no_grad():
            for t in range(a.T):
                logits, v, s, _, _ = agent.step(s, op, apv, o, dn)
                dist = torch.distributions.Categorical(logits=logits); act = dist.sample()
                o2, r, term, trunc, info = envs.step(act.numpy())
                done = np.logical_or(term, trunc)
                for k, val in (("op", op), ("ap", apv), ("o", o), ("dn", dn), ("a", act), ("lp", dist.log_prob(act)), ("v", v)): B[k].append(val)
                B["r"].append(torch.as_tensor(r, dtype=torch.float32)); B["d"].append(torch.as_tensor(term, dtype=torch.float32))
                fi = info.get("final_info", info)  # gymnasium >= 1.0 with same-step autoreset keeps episode stats under final_info
                if "episode" in fi:
                    for i in np.where(fi["_episode"])[0]: ep_returns.append(float(fi["episode"]["r"][i]))
                op, apv = o, act; o = torch.as_tensor(o2); dn = torch.as_tensor(done, dtype=torch.float32)
                # truncation: bootstrap with value of the final observation is skipped (small effect at 500 / 500 steps)
            _, v_last, _, _, _ = agent.step(s, op, apv, o, dn)
        Bt = {k: torch.stack(v) for k, v in B.items()}
        # GAE: episode boundary after step t when dn[t+1] == 1
        nxt_dn = torch.cat([Bt["dn"][1:], dn.unsqueeze(0)]); vals = torch.cat([Bt["v"], v_last.unsqueeze(0)])
        adv = torch.zeros_like(Bt["r"]); last = torch.zeros(a.envs)
        for t in reversed(range(a.T)):
            nonterm = 1 - Bt["d"][t]; cont = 1 - nxt_dn[t]
            delta = Bt["r"][t] + gamma * vals[t + 1] * nonterm * cont - vals[t]
            last = delta + gamma * lam * cont * nonterm * last; adv[t] = last
        ret = adv + Bt["v"]
        for _ in range(a.epochs):
            for idx in torch.randperm(a.envs).split(a.mb_envs):
                ss = s0[idx]; lps, vs, ents, auxs = [], [], [], []
                for t in range(a.T):
                    logits, v, ss, aux, _ = agent.step(ss, Bt["op"][t, idx], Bt["ap"][t, idx], Bt["o"][t, idx], Bt["dn"][t, idx])
                    dist = torch.distributions.Categorical(logits=logits)
                    lps.append(dist.log_prob(Bt["a"][t, idx])); vs.append(v); ents.append(dist.entropy()); auxs.append(aux)
                lp = torch.stack(lps); v = torch.stack(vs); ent = torch.stack(ents); aux = torch.stack(auxs)
                A = adv[:, idx]; A = (A - A.mean()) / (A.std() + 1e-8)
                ratio = (lp - Bt["lp"][:, idx]).exp()
                pg = -torch.min(ratio * A, ratio.clamp(1 - clip, 1 + clip) * A).mean()
                vl = 0.5 * ((v - ret[:, idx]) ** 2).mean()
                loss = pg + vf_c * vl - ent_c * ent.mean() + a.aux * aux.mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(agent.parameters(), 0.5); opt.step()
        step = u * a.envs * a.T
        rec = {"step": step, "ret_train": float(np.mean(ep_returns[-20:])) if ep_returns else None, "aux": float(aux.mean()), "sec": time.time() - t0}
        if u % a.eval_every == 0 or u == n_upd:
            rec["ret_eval"], rec["unc_eval"] = evaluate(agent, a.task, a.seed, episodes=10)
        log.append(rec); print(json.dumps(rec), flush=True)
    final = {}
    for cond, kw in (("clean", {}), ("noise0.5", {"noise": 0.5}), ("noise1", {"noise": 1.0}), ("drop0.2", {"drop": 0.2}), ("drop0.5", {"drop": 0.5})):
        r, pv = evaluate(agent, a.task, a.seed, episodes=30, **kw); final[cond] = {"return": r, "pred_var": pv}
    summ = {"task": a.task, "mem": a.mem, "seed": a.seed, "steps": a.steps, "params": nparams, "aux_weight": a.aux,
            "final_train_return_last20": float(np.mean(ep_returns[-20:])) if ep_returns else None, "eval": final, "wall_s": time.time() - t0}
    (out / "summary.json").write_text(json.dumps(summ, indent=1)); (out / "log.json").write_text(json.dumps(log))
    torch.save(agent.state_dict(), out / "agent.pt"); print("FINAL", json.dumps(summ), flush=True)


if __name__ == "__main__":
    main()
