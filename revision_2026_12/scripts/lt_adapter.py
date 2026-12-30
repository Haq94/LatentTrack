"""LT as an adapter (Haq, Dec 30). LT's latent z no longer decodes every predictor weight. It decodes FiLM parameters
(a scale and a shift for each hidden unit) that adapt one shared base predictor, which is trained like any network.
Predictor: x -> W1 -> FiLM(z) -> ReLU -> W2 -> FiLM(z) -> ReLU -> W3 -> (mean, log variance), H = 32 hidden units.
FiLM: u -> (1 + gamma(z)) * u + beta(z); gamma, beta come from LT's own HyperNet (z -> hh -> hh -> 4H), hh = HH.
Unchanged: encoder, GRU memory, posterior q(z_t | h_t), transition p(z_t | h_{t-1}, z_{t-1}), ELBO, forecast as a mixture over z.
Sizes chosen to match VRNN's parts on road (x_dim 14): adapter HyperNet 992 vs VRNN decoder 1,070; enc_dim 15 fills the total to about 20,800.
"""
import torch, torch.nn as nn
from models.hypernet import HyperNet
from models.latenttrack import LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX

H, HH, ENC_DIM = 32, 6, 15

# Small version (_films, Haq Dec 30: keep the shared predictor small, put the freed parameters into the parts matched to VRNN):
# H = 9 (his original predictor size), HH = 16, enc_dim 20 (GRU 16,512 vs VRNN 17,280).
SMALL = dict(H=9, HH=16, ENC_DIM=20)

def make_adapter(build, cfg, x_dim, y_dim, H=H, HH=HH, ENC_DIM=ENC_DIM):
    c = dict(cfg); c["enc_dim"] = ENC_DIM
    model = build(c)
    base = model.__class__
    class LTAdapter(base):
        def _apply_lt_full(self, x, theta):
            g1, b1, g2, b2 = torch.split(theta, H, dim=-1)
            u = torch.relu((1 + g1) * self.base1(x) + b1)
            u = torch.relu((1 + g2) * self.base2(u) + b2)
            mu, logvar = torch.chunk(self.base3(u), 2, dim=-1)
            return mu, logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
    model.__class__ = LTAdapter
    model.base1 = nn.Linear(x_dim, H); model.base2 = nn.Linear(H, H); model.base3 = nn.Linear(H, 2 * y_dim)
    model.hyper = HyperNet(model.z_dim, 4 * H, hidden_dim=HH)
    with torch.no_grad():
        last = model.hyper.net[-1]; last.weight.mul_(0.1); last.bias.zero_()   # start close to the shared base predictor
    model.out_params = 4 * H; model.layer_shapes = None
    return model
