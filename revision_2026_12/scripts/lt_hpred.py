"""Ablation (diagnostic only, Dec 30): LT whose predictor also sees its memory, like VRNN's decoder does.
The predictor input becomes [x_t, P h_{t-1}] with P a learned 64 -> K_H linear map (K_H = 4).
The hypernet still sets all predictor weights from z; encoder, memory, posterior, transition and ELBO are LT's own.
Built with x_dim + K_H so the hypernet emits weights for the wider input; the encoder is rebuilt at the true x_dim.
"""
import torch, torch.nn as nn
from models.backbones.gru_summarizer import Enc

K_H = 4

def make_hpred(build, cfg, x_dim, y_dim):
    c = dict(cfg); c["x_dim"] = x_dim + K_H
    model = build(c)
    base = model.__class__
    class LTHPred(base):
        def _apply_lt_full(self, x, theta_flat):
            hc = self._hctx
            if hc is not None:
                hc = hc.squeeze(0) if hc.dim() == 3 else hc
                p = self.hproj(hc.to(x.dtype))                      # (B, K_H)
                p = p.repeat(x.shape[0] // p.shape[0], 1)           # rows are K-major over B (N = 1)
            else:
                p = torch.zeros(x.shape[0], K_H, dtype=x.dtype, device=x.device)
            return base._apply_lt_full(self, torch.cat([x, p], -1), theta_flat)
        def elbo_step(self, h_prev, x_t, y_t, beta=1.0, K=1):
            self._hctx = h_prev
            try: return base.elbo_step(self, h_prev, x_t, y_t, beta=beta, K=K)
            finally: self._hctx = None
        def predict(self, h_prev, x_t, K=10):
            self._hctx = h_prev
            try: return base.predict(self, h_prev=h_prev, x_t=x_t, K=K)
            finally: self._hctx = None
    model.__class__ = LTHPred
    model._hctx = None
    model.enc = Enc(x_dim=x_dim, y_dim=y_dim, enc_dim=int(cfg["enc_dim"]))
    model.hproj = nn.Linear(model.h_dim, K_H)
    return model
