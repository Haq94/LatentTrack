"""Innovation-gated LT (revision Dec 30, Haq asked for innovation gating).
Before reading y_t, LT forecasts y_t from h_{t-1} (its own predictive, K_GATE samples, moment matched, no gradient).
s_t = log(mean over outputs of (y_t - mean)^2 / var), the squared innovation in SD units (log scale).
g_t = sigmoid(a + b * s_t), two learned scalars, a starts at 4 (g about 0.98, almost plain LT), b at 0.
Memory update: h_t = h_{t-1} + g_t * (GRU(h_{t-1}, Enc(x_t, y_t)) - h_{t-1}).
Nothing else changes: posterior q(z_t | h_t), transition / prior, hypernet predictor, ELBO and forecast are LT's own.
"""
import torch, torch.nn as nn

K_GATE = 4

class GatedSumm(nn.Module):
    def __init__(self, inner):
        super().__init__(); self.inner = inner; self.hidden_dim = inner.hidden_dim; self.g = None
    def init_state(self, *a, **k): return self.inner.init_state(*a, **k)
    def forward(self, h_prev, e_t):
        h = self.inner(h_prev, e_t)
        if self.g is None or h_prev is None: return h
        return h_prev + self.g.to(h.dtype) * (h - h_prev)

def make_gated(model):
    base = model.__class__
    class LTInnov(base):
        def _gate(self, h_prev, x_t, y_t):
            if h_prev is None: return None
            x3 = x_t.unsqueeze(1) if x_t.dim() == 2 else x_t
            y3 = y_t.unsqueeze(1) if y_t.dim() == 2 else y_t
            B, N, Dy = y3.shape
            with torch.no_grad():
                mu, lv = base.predict(self, h_prev=h_prev, x_t=x3, K=K_GATE)       # (K, B*N, Dy)
                m = mu.mean(0); v = (lv.exp() + mu.pow(2)).mean(0) - m.pow(2)
                s = torch.log(((y3.reshape(B * N, Dy) - m).pow(2) / v.clamp_min(1e-8)).mean(-1) + 1e-6)
                s = s.view(B, N).mean(1)
            g = torch.sigmoid(self.gate_a + self.gate_b * s.to(self.gate_a.dtype))
            return g.view(1, B, 1)
        def elbo_step(self, h_prev, x_t, y_t, beta=1.0, K=1):
            self.summ.g = self._gate(h_prev, x_t, y_t)
            try: return base.elbo_step(self, h_prev, x_t, y_t, beta=beta, K=K)
            finally: self.summ.g = None
        def update_state(self, h_prev, x_t, y_t, K=1, double=True):
            with torch.no_grad():
                self.summ.g = self._gate(h_prev, x_t, y_t)
                try: return base.update_state(self, h_prev, x_t, y_t, K=K, double=double)
                finally: self.summ.g = None
    model.__class__ = LTInnov
    model.summ = GatedSumm(model.summ)
    p = next(model.parameters())
    model.gate_a = nn.Parameter(torch.tensor(4.0, dtype=p.dtype)); model.gate_b = nn.Parameter(torch.tensor(0.0, dtype=p.dtype))
    return model
