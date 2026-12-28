"""Plain GRU baseline with a Gaussian output (revision, Dec 28; Haq approved). Same interface as his DSSM/VRNN so his
train_stateful and eval_regression_stateful run it unchanged:
  h_t = GRUCell(phi_e([x_t, y_t]), h_{t-1})              (filter state over past inputs and targets, like the others)
  p(y_t | h_{t-1}, x_t) = N(mu, exp(logvar)), [mu, logvar] = dec([h_{t-1}, x_t])
Training loss = one-step predictive Gaussian NLL (no latent, KL = 0). predict() returns K identical samples, so the
K-sample mixture NLL used for every model equals this Gaussian's NLL. Sizes: embed 20, state 64, decoder 44
(20,690 parameters with 12 inputs, matching LT-S 20,565 / VRNN 20,722 on air quality). Log-variance clamp [-16, 6] as in his models."""
import math, torch, torch.nn as nn
LO, HI = -16.0, 6.0
def _bnd(x): return x.unsqueeze(1) if x.dim() == 2 else x
class GRUGauss(nn.Module):
    def __init__(self, x_dim, y_dim, h_dim=64, e_dim=20, dec_dim=44):
        super().__init__()
        self.x_dim, self.y_dim, self.h_dim, self.e_dim = int(x_dim), int(y_dim), int(h_dim), int(e_dim)
        self.phi_e = nn.Sequential(nn.Linear(self.x_dim + self.y_dim, e_dim), nn.ReLU(), nn.Linear(e_dim, e_dim), nn.ReLU())
        self.gru = nn.GRUCell(e_dim, h_dim)
        self.dec = nn.Sequential(nn.Linear(h_dim + self.x_dim, dec_dim), nn.ReLU(), nn.Linear(dec_dim, 2 * self.y_dim))
    def init_state(self, batch_size, device=None, double=True):
        return torch.zeros(batch_size, self.h_dim, device=device or next(self.parameters()).device, dtype=torch.float64 if double else torch.float32)
    def _h(self, h): return h.squeeze(0) if h.dim() == 3 else h
    def _out(self, h_prev, x_t):
        x = _bnd(x_t); B, N, Dx = x.shape; xf = x.reshape(B * N, Dx)
        hr = self._h(h_prev).repeat_interleave(N, dim=0)
        mu, lv = torch.chunk(self.dec(torch.cat([hr, xf], -1)), 2, -1); return mu, lv.clamp(LO, HI), B, N
    def _step(self, h_prev, x_t, y_t):
        x, y = _bnd(x_t), _bnd(y_t); B, N, _ = x.shape
        r = self.phi_e(torch.cat([x, y], -1).reshape(B * N, -1)).reshape(B, N, self.e_dim).mean(1)
        return self.gru(r, self._h(h_prev))
    def elbo_step(self, h_prev, x_t, y_t, beta=1.0, K=1):
        mu, lv, B, N = self._out(h_prev, x_t); y = _bnd(y_t).reshape(B * N, -1)
        nll = (0.5 * (math.log(2 * math.pi) + lv + (y - mu) ** 2 / lv.exp())).sum(-1).view(B, N).sum(-1).mean()
        return nll, {"nll": float(nll.item()), "kl": 0.0, "loss": float(nll.item())}, self._step(h_prev, x_t, y_t)
    @torch.no_grad()
    def predict(self, h_prev, x_t, K=10):
        mu, lv, B, N = self._out(h_prev, x_t); K = int(K)
        return mu.unsqueeze(0).expand(K, *mu.shape).contiguous(), lv.unsqueeze(0).expand(K, *lv.shape).contiguous()
    @torch.no_grad()
    def update_state(self, h_prev, x_t, y_t, K=1, double=True): return self._step(h_prev, x_t, y_t)
if __name__ == "__main__":
    m = GRUGauss(12, 1); print(sum(p.numel() for p in m.parameters()))
