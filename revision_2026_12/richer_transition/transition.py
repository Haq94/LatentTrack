"""A richer latent transition for LatentTrack-Structured (approved test, Dec 23).

Paper's TransitionHead: one Linear layer, [h_{t-1}, z_{t-1}] -> (mean, log-variance) of z_t, so the mean is
affine in z_{t-1} and nothing pushes it to keep the previous latent (trained gain <= 0.22 on Jena).

GatedResidualTransition:
  u     = MLP([h_{t-1}, z_{t-1}])             two hidden layers of width 64, SiLU
  g     = sigmoid(W_g [h_{t-1}, z_{t-1}] + b_g)  per-dimension gate, b_g = -2 at init (starts close to carrying z over)
  mean  = (1 - g) * z_{t-1} + g * (W_m u + b_m)
  logvar= W_v u + b_v
Same inputs, outputs and clamping as the paper's head, so it drops into LatentTrack unchanged."""
import torch, torch.nn as nn
from models.latenttrack import LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX


class GatedResidualTransition(nn.Module):
    def __init__(self, h_dim: int, z_dim: int, hidden: int = 64):
        super().__init__()
        d = h_dim + z_dim
        self.mlp = nn.Sequential(nn.Linear(d, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.gate = nn.Linear(d, z_dim); nn.init.constant_(self.gate.bias, -2.0)
        self.mean = nn.Linear(hidden, z_dim); self.logvar = nn.Linear(hidden, z_dim)

    def forward(self, h, z_prev):
        if h.dim() == 3: h = h.squeeze(0)
        inp = torch.cat([h, z_prev], -1); u = self.mlp(inp); g = torch.sigmoid(self.gate(inp))
        mu = (1 - g) * z_prev + g * self.mean(u)
        return mu, self.logvar(u).clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)


def install():
    """Make every LatentTrack built afterwards use the gated transition (the paper's file is not edited)."""
    import models.latenttrack as L
    L.TransitionHead = GatedResidualTransition
