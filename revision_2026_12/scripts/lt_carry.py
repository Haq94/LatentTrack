"""Variant 3 (revision, Dec 27): LatentTrack-Structured whose update also sees the previous latent,
q(z_t | h_t, z_{t-1}), with the drawn z carried forward as part of the filter state.
The generative side is his model unchanged: transition p(z_t | z_{t-1}, h_{t-1}), hypernet theta_t = g(z_t), emission p(y_t | x_t; theta_t).
Training uses the standard state-space bound E_q[log p(y_t|x_t,z_t)] - KL(q(z_t|h_t,z_{t-1}) || p(z_t|z_{t-1},h_{t-1})) along the carried path.
State = concat(h, z) on the last axis, so his trainer, which treats the state as an opaque tensor, runs it unchanged."""
import torch
from models.latenttrack import LatentTrack, PosteriorHead, nll_gaussian, LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX
from utils.general import flatten_time_node

class LTCarry(LatentTrack):
    def __init__(self, *a, **kw):
        kw["structured"] = True
        super().__init__(*a, **kw)
        self.posterior = PosteriorHead(self.h_dim + self.z_dim, self.z_dim)

    def init_state(self, batch_size, device, double=True):
        h = super().init_state(batch_size=batch_size, device=device, double=double)
        return torch.cat([h, torch.zeros(*h.shape[:-1], self.z_dim, dtype=h.dtype, device=h.device)], -1)

    def _split(self, s):
        return s[..., :self.h_dim], s[..., self.h_dim:]

    def _q(self, h, zp):
        h2 = h.squeeze(0) if h.dim() == 3 else h; z2 = zp.squeeze(0) if zp.dim() == 3 else zp
        mu, lv = self.posterior(torch.cat([h2, z2], -1)); return torch.distributions.Normal(mu, torch.exp(0.5 * lv))

    def _lik(self, x_flat, theta):
        f = self._apply_lt_head if self.lt_head_only else self._apply_lt_full
        mu, lv = f(x_flat, theta); return mu, lv.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

    def elbo_step(self, s_prev, x_t, y_t, beta=1.0, K=1):
        h_prev, z_prev = self._split(s_prev)
        h_curr = LatentTrack.update_state(self, h_prev, x_t, y_t)
        q = self._q(h_curr, z_prev)
        p = self.transition_dist(h_prev, z_prev.squeeze(0) if z_prev.dim() == 3 else z_prev)
        if x_t.dim() == 3:
            B, N = x_t.shape[0], x_t.shape[1]; x_flat = flatten_time_node(x_t); y_flat = flatten_time_node(y_t)
        else:
            B, N = x_t.shape[0], 1; x_flat, y_flat = x_t, y_t
        nll = 0.0
        for _ in range(K):
            th = self.hyper(q.rsample())
            if N > 1: th = th.repeat_interleave(N, dim=0)
            mu, lv = self._lik(x_flat, th)
            nll = nll + nll_gaussian(y_flat, mu, lv).sum(-1).view(B, N).sum(-1).mean()
        E_nll = nll / K; kl = torch.distributions.kl.kl_divergence(q, p).sum(-1).mean()
        loss = E_nll + beta * kl
        s_new = torch.cat([h_curr, q.rsample().unsqueeze(0).to(h_curr.dtype)], -1)
        return loss, {"nll": float(E_nll.detach()), "kl": float(kl.detach()), "loss": float(loss.detach())}, s_new

    def update_state(self, h_prev, x_t, y_t, K=1, double=True):
        hp, zp = self._split(h_prev)
        h_curr = LatentTrack.update_state(self, hp, x_t, y_t)
        return torch.cat([h_curr, self._q(h_curr, zp).sample().unsqueeze(0).to(h_curr.dtype)], -1)

    def predict(self, h_prev, x_t, K=1):
        hp, zp = self._split(h_prev)
        B, N_t, D_x = x_t.shape; x_flat = flatten_time_node(x_t); K = int(K)
        p = self.transition_dist(hp, zp.squeeze(0) if zp.dim() == 3 else zp)
        z = p.sample((K,)).reshape(K * B, self.z_dim)
        th = self.hyper(z).repeat_interleave(N_t, dim=0)
        x_rep = x_flat.unsqueeze(0).expand(K, B * N_t, D_x).reshape(K * B * N_t, D_x)
        mu, lv = self._lik(x_rep, th)
        return mu.view(K, B * N_t, self.y_dim), lv.view(K, B * N_t, self.y_dim)
