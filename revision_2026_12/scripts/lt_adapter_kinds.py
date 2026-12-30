"""Adapter taxonomy for LT (Haq, Dec 30). One small shared predictor x -> 9 -> 9 -> 2 (mean, log variance), trained as a normal
network; LT's latent z (through LT's own HyperNet, z -> hh -> hh -> P) sets only an adapter on it. Everything else is LT's own:
encoder, GRU memory, posterior q(z_t | h_t), transition p(z_t | h_{t-1}, z_{t-1}), ELBO, forecast as a mixture over z.
Kinds (P = numbers z sets):
  film        scale and shift per hidden unit, each layer            P = 4H
  film_shared one scale and shift vector used at both layers        P = 2H
  shift       shift per hidden unit, each layer                     P = 2H
  scale       scale per hidden unit, each layer                     P = 2H
  lora1/lora2 rank-r change u v^T to each weight matrix             P = r * sum(in + out)
  last        z sets the output layer; hidden layers shared         P = 2*(H+1) for y_dim 1
  subspace    weights = theta0 + B alpha(z), B a learned 8-direction basis   P = 8
hh and enc_dim per kind keep the adapter near VRNN's decoder (1,070) and the total near VRNN's 20,794 on road.
"""
import torch, torch.nn as nn, torch.nn.functional as F
from models.hypernet import HyperNet
from models.latenttrack import LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX

H0 = 9
KINDS = {"film": (16, 20), "film_shared": (21, 20), "shift": (21, 20), "scale": (21, 20),
         "lora1": (13, 20), "lora2": (8, 20), "last": (21, 20), "subspace": (16, 14),
         # Dec 30 (Haq: start with LoRA variants): LoRA on the wide 2 x 32 predictor (the wide FiLM adapter won road seed 0), and
         # shared-basis LoRA: each layer gets U diag(s(z)) V^T with U, V learned and shared, so z sets only 4 numbers per layer.
         "lora1w": (6, 14, 32), "lora2w": (4, 13, 32), "lorab4": (24, 19)}   # kind: (hh, enc_dim[, H])
R_SUB = 8

def make_kind(build, cfg, x_dim, y_dim, kind, hh=None, enc=None, H=None, z=None, trans_hidden=None):
    hh = hh or KINDS[kind][0]; enc = enc or KINDS[kind][1]; H = H or (KINDS[kind][2] if len(KINDS[kind]) > 2 else H0)
    c = dict(cfg); c["enc_dim"] = enc
    if z: c["z_dim"] = int(z)
    model = build(c); base = model.__class__
    shapes = [(x_dim, H), (H, H), (H, 2 * y_dim)]                     # (in, out)
    n_full = sum(i * o + o for i, o in shapes)
    r = {"lora1": 1, "lora2": 2, "lora1w": 1, "lora2w": 2, "lorab4": 4}.get(kind, 0)
    P = {"film": 4 * H, "film_shared": 2 * H, "shift": 2 * H, "scale": 2 * H, "last": H * 2 * y_dim + 2 * y_dim,
         "subspace": R_SUB, "lorab4": r * len(shapes)}.get(kind, r * sum(i + o for i, o in shapes))

    def unpack(th):                                                   # flat (R, n_full) -> [(W (R,o,i), b (R,o))]
        out, k = [], 0
        for i, o in shapes:
            W = th[:, k:k + i * o].view(-1, o, i); k += i * o; b = th[:, k:k + o]; k += o; out.append((W, b))
        return out

    class LTAdapterKind(base):
        def _apply_lt_full(self, x, theta):
            L = [self.b1, self.b2, self.b3]
            if kind in ("film", "film_shared", "shift", "scale"):
                if kind == "film": g1, s1, g2, s2 = torch.split(theta, H, -1)
                elif kind == "film_shared": g1, s1 = torch.split(theta, H, -1); g2, s2 = g1, s1
                elif kind == "shift": s1, s2 = torch.split(theta, H, -1); g1 = g2 = torch.zeros_like(s1)
                else: g1, g2 = torch.split(theta, H, -1); s1 = s2 = torch.zeros_like(g1)
                u = torch.relu((1 + g1) * L[0](x) + s1); u = torch.relu((1 + g2) * L[1](u) + s2); out = L[2](u)
            elif kind == "last":
                W = theta[:, :H * 2 * y_dim].view(-1, 2 * y_dim, H); b = theta[:, H * 2 * y_dim:]
                u = torch.relu(L[1](torch.relu(L[0](x))))
                out = L[2](u) + torch.einsum("boi,bi->bo", W, u) + b    # shared output layer plus the z-set change
            elif kind == "lorab4":
                u = x
                for li in range(len(shapes)):
                    sc = theta[:, li * r:(li + 1) * r]                                     # (B, r) from z
                    u = L[li](u) + ((u @ self.lb_v[li]) * sc) @ self.lb_u[li].t()        # U diag(s) V^T u
                    if li < 2: u = torch.relu(u)
                out = u
            elif kind.startswith("lora"):
                u, k = x, 0
                for li, (i, o) in enumerate(shapes):
                    a = theta[:, k:k + o * r].view(-1, o, r); k += o * r; v = theta[:, k:k + i * r].view(-1, i, r); k += i * r
                    u = L[li](u) + torch.einsum("bor,bi,bir->bo", a, u, v)
                    if li < 2: u = torch.relu(u)
                out = u
            else:  # subspace
                th = self.theta0.unsqueeze(0) + theta @ self.basis.t()
                u = x
                for li, (W, b) in enumerate(unpack(th)):
                    u = torch.einsum("boi,bi->bo", W, u) + b
                    if li < 2: u = torch.relu(u)
                out = u
            mu, logvar = torch.chunk(out, 2, dim=-1)
            return mu, logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

    model.__class__ = LTAdapterKind
    if kind == "subspace":
        ref = nn.ModuleList([nn.Linear(i, o) for i, o in shapes])
        model.theta0 = nn.Parameter(torch.cat([t for l in ref for t in (l.weight.flatten(), l.bias)]).detach())
        model.basis = nn.Parameter(0.01 * torch.randn(n_full, R_SUB))
        model.b1 = model.b2 = model.b3 = None
    else:
        model.b1, model.b2, model.b3 = (nn.Linear(i, o) for i, o in shapes)
        if kind == "lorab4":
            model.lb_u = nn.ParameterList([nn.Parameter(0.1 * torch.randn(o, r)) for i, o in shapes])
            model.lb_v = nn.ParameterList([nn.Parameter(0.1 * torch.randn(i, r)) for i, o in shapes])
    model.hyper = HyperNet(model.z_dim, P, hidden_dim=hh)
    with torch.no_grad():
        last = model.hyper.net[-1]; last.weight.mul_(0.1); last.bias.zero_()   # start close to the shared predictor
    if trans_hidden and hasattr(model, "transition"):
        zd = model.z_dim
        model.transition.net = nn.Sequential(nn.Linear(model.h_dim + zd, trans_hidden), nn.ReLU(), nn.Linear(trans_hidden, 2 * zd))
    model.out_params = P; model.layer_shapes = None; model.adapter_kind = kind
    return model

# Ablations of the small FiLM adapter (Dec 30): one change at a time; the GRU input size (enc_dim) is then re-chosen so the
# total stays as close as possible to VRNN's total for the same inputs (VRNN unchanged).
ABL = {"hh8": dict(hh=8), "hh32": dict(hh=32), "z4": dict(z=4), "z16": dict(z=16), "H5": dict(H=5), "H16": dict(H=16),
       "trmlp": dict(trans_hidden=32)}

def make_ablation(build, cfg, x_dim, y_dim, key, vrnn_cfg=None):
    import json as _j
    from pathlib import Path as _P
    import run_faithful as _RF
    if vrnn_cfg is None:
        vc = dict(cfg); vc.update(_j.loads((_RF.SRC / "configs" / "VRNN.json").read_text())); vc["x_dim"] = x_dim; vc["y_dim"] = y_dim
    else: vc = vrnn_cfg
    target = sum(p.numel() for p in build(vc).parameters())
    best = None
    for e in range(4, 41):
        m = make_kind(build, cfg, x_dim, y_dim, "film", enc=e, **ABL[key]); n = sum(p.numel() for p in m.parameters())
        if best is None or abs(n - target) < abs(best[1] - target): best = (e, n)
    return make_kind(build, cfg, x_dim, y_dim, "film", enc=best[0], **ABL[key])
