# models/latenttrack.py

from __future__ import annotations

from typing import Dict, Tuple, Optional
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.hypernet import HyperNet
from models.backbones.gru_summarizer import Enc, GRUSummarizer
from utils.general import flatten_time_node


# ------------------------------- helpers -------------------------------

LOGVAR_CLAMP_MIN = -16
LOGVAR_CLAMP_MAX = 6

def _ensure_BND(x: torch.Tensor) -> torch.Tensor:
    """Make x shape (B, N, D). Accepts (B,D) or (B,N,D)."""
    if x.ndim == 2:
        return x.unsqueeze(1)
    if x.ndim == 3:
        return x
    raise ValueError(f"Expected (B,D) or (B,N,D), got {tuple(x.shape)}")


def nll_gaussian(y: torch.Tensor, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """
    Elementwise NLL terms for diagonal Gaussian parameterized by (mu, logvar).

    Args:
        y, mu, logvar: (..., D_y) where logvar = log(variance).

    Returns:
        nll_terms: (..., D_y); sum over last dim gives per-example NLL.
    """
    # clamp logvar for stability (avoid tiny/huge variances)
    logvar = logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)  # std ~ [exp(LOGVAR_CLAMP_MIN/2), exp(LOGVAR_CLAMP_MAX/2)]
    var = torch.exp(logvar)
    # var = torch.exp(logvar).clamp_min(1e-12)
    return 0.5 * (math.log(2.0 * math.pi) + logvar + (y - mu) ** 2 / var)



def _extract_linear_shapes_from_predictor(predictor: nn.Module, y_dim: int):
    """
    Return ordered list of (in_features, out_features) for ALL Linear layers.
    Final layer must output 2*y_dim (mu, logvar).
    """
    if hasattr(predictor, "layer_shapes"):
        shapes = list(predictor.layer_shapes)
    elif isinstance(predictor, nn.Sequential):
        shapes = [(m.in_features, m.out_features) for m in predictor.children() if isinstance(m, nn.Linear)]
    else:
        raise ValueError("Predictor must be nn.Sequential of Linears or expose `layer_shapes`.")
    if not shapes:
        raise ValueError("No Linear layers found in predictor.")
    if shapes[-1][1] != 2 * y_dim:
        raise ValueError(f"Final linear must output 2*y_dim={2*y_dim}, got {shapes[-1][1]}.")
    return shapes


# ------------------------------- heads -------------------------------

class PriorHead(nn.Module):
    def __init__(self, h_dim: int, z_dim: int):
        super().__init__()
        self.net = nn.Linear(h_dim, 2 * z_dim)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # accept (1,B,H) or (B,H)
        if h.dim() == 3:
            h = h.squeeze(0)
        h = self.net(h)
        mu, logvar = torch.chunk(h, 2, dim=-1)
        return mu, logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)


class PosteriorHead(nn.Module):
    def __init__(self, h_dim: int, z_dim: int):
        super().__init__()
        self.net = nn.Linear(h_dim, 2 * z_dim)

    def forward(self, h: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if h.dim() == 3:
            h = h.squeeze(0)
        h = self.net(h)
        mu, logvar = torch.chunk(h, 2, dim=-1)
        return mu, logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)


class TransitionHead(nn.Module):
    def __init__(self, h_dim: int, z_dim: int):
        super().__init__()
        self.net = nn.Linear(h_dim + z_dim, 2 * z_dim)

    def forward(self, h: torch.Tensor, z_prev: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        if h.dim() == 3:
            h = h.squeeze(0)
        h = self.net(torch.cat([h, z_prev], dim=-1))
        mu, logvar = torch.chunk(h, 2, dim=-1)
        return mu, logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)


# ------------------------------- LatentTrack -------------------------------

class LatentTrack(nn.Module):
    """
    LatentTrack core:
      - q(z_t | h_t) via PosteriorHead
      - either:
          (unstructured) p(z_t | h_{t-1}) via PriorHead
          (structured)   p(z_t | z_{t-1}, h_{t-1}) via TransitionHead
      - hypernet maps z_t -> predictor weights (LT-full by default)
      - elbo_step supports N_t sets at each time t:
          * state update done externally (you already have Enc + GRUSummarizer)
          * reconstruction scored per-point (sum over points), as in VRNN
    """

    def __init__(self, h_dim, x_dim, y_dim, z_dim=8, hyper_hidden_dim=32, enc_dim=16,
                 kl_mc=1, backbone=None, predictor=None, lt_head_only=False, structured=False,
                 enc=None, summ=None):
        super().__init__()
        self.h_dim = int(h_dim)
        self.x_dim = int(x_dim)
        self.y_dim = int(y_dim)

        self.z_dim = int(z_dim)
        # self.K = int(K)
        self.lt_head_only = bool(lt_head_only)

        self.structured = bool(structured)
        self.kl_mc = kl_mc

        # Encoder and summarizer
        self.enc = enc if enc is not None else Enc(x_dim=x_dim, y_dim=y_dim, enc_dim=enc_dim)
        self.summ = summ if summ is not None else GRUSummarizer(in_dim=enc_dim, hidden_dim=h_dim)

        # heads
        self.posterior = PosteriorHead(h_dim, z_dim)

        if self.structured:
            self.transition = TransitionHead(h_dim, z_dim)
        else:
            self.prior = PriorHead(h_dim, z_dim)

        # predictor parameterization
        if self.lt_head_only:
            # kept for completeness; requires a feature_body with .out_feat
            if predictor is None:
                raise ValueError("LT-head requires a feature body as `predictor`.")
            self.feature_body = predictor
            self.feat_dim = getattr(predictor, "out_feat", None)
            if self.feat_dim is None:
                raise ValueError("Feature body must have attribute `out_feat` (feature size).")
            final_out = 2 * y_dim
            self.out_params = self.feat_dim * final_out + final_out
            self.layer_shapes = None
        else:
            # LT-full: unpack and apply a meta-MLP matching `predictor`'s Linear layers
            if predictor is None:
                raise ValueError("LT-full requires a predictor template (nn.Sequential of Linears).")
            self.feature_body = None
            self.layer_shapes = _extract_linear_shapes_from_predictor(predictor, y_dim)
            self.out_params = sum(out_f * in_f + out_f for (in_f, out_f) in self.layer_shapes)

        self.hyper = HyperNet(self.z_dim, self.out_params, hidden_dim=hyper_hidden_dim)

    def init_state(self, batch_size: int, device: torch.device | str, double: bool = True) -> torch.Tensor:
        """
        Initialize the recurrent state h_0.
        Returns:
            s0: (1, B, h_dim)
        """
        dtype = torch.float64 if double else torch.float32
        # if self.summ is None:
        #     raise RuntimeError("LatentTrack.init_state requires self.summ to be set.")
        return self.summ.init_state(batch_size=batch_size, device=device, dtype=dtype)


    # ---- distributions ----

    def prior_dist(self, h_prev: torch.Tensor) -> torch.distributions.Normal:
        if self.structured:
            raise RuntimeError("prior_dist called but model is structured=True (no prior head).")
        mu, logvar = self.prior(h_prev)
        logvar = logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
        return torch.distributions.Normal(mu, torch.exp(0.5 * logvar))

    def posterior_dist(self, h_curr: torch.Tensor) -> torch.distributions.Normal:
        mu, logvar = self.posterior(h_curr)
        logvar = logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
        return torch.distributions.Normal(mu, torch.exp(0.5 * logvar))

    def transition_dist(self, h_prev: torch.Tensor, z_prev: torch.Tensor) -> torch.distributions.Normal:
        if not self.structured:
            raise RuntimeError("transition_dist called but model is structured=False (no transition head).")
        mu, logvar = self.transition(h_prev, z_prev)
        logvar = logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
        return torch.distributions.Normal(mu, torch.exp(0.5 * logvar))


    # ---- apply LT-head ----

    def _apply_lt_head(self, x: torch.Tensor, theta_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        B = x.shape[0]
        feats = self.feature_body(x)  # (B, feat_dim)
        final_out = 2 * self.y_dim
        p_w = self.feat_dim * final_out
        W = theta_flat[:, :p_w].view(B, final_out, self.feat_dim)
        b = theta_flat[:, p_w : p_w + final_out]
        logits = torch.einsum("boi,bi->bo", W, feats) + b
        mu, logvar = torch.chunk(logits, 2, dim=-1)
        return mu, logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

    # ---- apply LT-full ----

    def _unpack_full(self, theta_flat: torch.Tensor):
        # assert self.layer_shapes is not None, "LT-full requires layer_shapes."
        B, P = theta_flat.shape
        params, offset = [], 0
        for (in_f, out_f) in self.layer_shapes:
            w_n = out_f * in_f
            W = theta_flat[:, offset : offset + w_n].view(B, out_f, in_f)
            offset += w_n
            b = theta_flat[:, offset : offset + out_f]
            offset += out_f
            params.append((W, b))
        # if offset != P:
        #     raise RuntimeError(f"Unpack mismatch: used {offset} of {P} parameters.")
        return params

    def _apply_lt_full(self, x: torch.Tensor, theta_flat: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        params = self._unpack_full(theta_flat)
        h = x
        for i, (W, b) in enumerate(params):
            h = torch.einsum("boi,bi->bo", W, h) + b
            if i < len(params) - 1:
                h = F.relu(h)
        mu, logvar = torch.chunk(h, 2, dim=-1)
        return mu, logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

    # ---- structured KL helper ----

    def expected_kl_to_transition(
        self,
        q_t: torch.distributions.Normal,
        q_tm1: torch.distributions.Normal,
        h_prev: torch.Tensor,
        mc: int,
    ) -> torch.Tensor:
        """
        E_{z_{t-1}~q_tm1} KL(q_t || p(.|z_{t-1}, h_prev)), scalar (mean over batch).
        """
        mc = int(mc)
        # if mc < 1:
        #     raise ValueError(f"mc must be >=1, got {mc}")

        kl_acc = torch.zeros((), device=h_prev.device, dtype=q_t.loc.dtype)
        for _ in range(mc):
            z_prev = q_tm1.rsample()  # (B, z_dim)
            p_t = self.transition_dist(h_prev, z_prev)
            kl_acc = kl_acc + torch.distributions.kl.kl_divergence(q_t, p_t).sum(-1).mean()
        return kl_acc / float(mc)

    # ---- training step (N_t-aware) ----

    def elbo_step(self, h_prev, x_t, y_t, beta=1.0, K=1):
        if self.enc is None or self.summ is None:
            raise RuntimeError("LatentTrack.elbo_step requires self.enc and self.summ to be set.")
        
        structured = self.structured

        # ---- grad-enabled pooled state update ----
        if x_t.dim() == 2:
            e_t = self.enc(x_t, y_t)                            # (B, 1, E)
            h_curr = self.summ(h_prev, e_t)                     # (1, B, H)
        elif x_t.dim() == 3:
            B, N, Dx = x_t.shape
            Dy = y_t.shape[-1]
            # x_flat_enc = x_t.reshape(B * N, Dx)
            # y_flat_enc = y_t.reshape(B * N, Dy)
            x_flat_enc = flatten_time_node(x_t)
            y_flat_enc = flatten_time_node(y_t)

            e_flat = self.enc(x_flat_enc, y_flat_enc)           # (B*N, 1, E)
            e_flat = e_flat.squeeze(1)                          # (B*N, E)
            e_pool = e_flat.reshape(B, N, -1).mean(dim=1)       # (B, E)
            e_t = e_pool.unsqueeze(1)                           # (B, 1, E)

            h_curr = self.summ(h_prev, e_t)                     # (1, B, H)
        else:
            raise ValueError(f"x_t must be (B,D) or (B,N,D). Got {tuple(x_t.shape)}")

        # ---- posterior/prior ----
        q = self.posterior_dist(h_curr)                         # q(z_t | D_{1:t})
        if structured:
            kl_mc = self.kl_mc
            qm1 = self.posterior_dist(h_prev)                   # q(z_{t-1} | D_{1:t-1})
        else:
            p = self.prior_dist(h_prev)                         # p(z_t | D_{1:t-1})

        # ---- handle (B,N,*) by flattening for likelihood, but keep z at (B,*) ----
        if x_t.dim() == 3:
            B, N, Dx = x_t.shape
            # x_flat = x_t.reshape(B * N, Dx)
            # y_flat = y_t.reshape(B * N, y_t.shape[-1])
            x_flat = flatten_time_node(x_t)
            y_flat = flatten_time_node(y_t)
        else:
            B = x_t.shape[0]
            N = 1
            x_flat = x_t
            y_flat = y_t

        # ---- MC estimate of E_q [ -log p(y|x,z) ] ----
        nll_sum = 0.0
        for _ in range(K):
            z = q.rsample()                  # (B, z_dim)
            theta = self.hyper(z)            # (B, out_params)

            # expand theta across N if we had set-valued observations
            if N > 1:
                theta = theta.repeat_interleave(N, dim=0)   # (B*N, out_params)

            if self.lt_head_only:
                mu, logvar = self._apply_lt_head(x_flat, theta)
            else:
                mu, logvar = self._apply_lt_full(x_flat, theta)

            logvar = logvar.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

            nll_terms = nll_gaussian(y_flat, mu, logvar)          # (B*N, D_y)
            nll_k = nll_terms.sum(dim=-1).view(B, N).sum(dim=-1).mean()  # scalar (sum over points, mean over batch)
            nll_sum = nll_sum + nll_k

        E_nll = nll_sum / K
        if structured:
            kl = self.expected_kl_to_transition(q_t=q, q_tm1=qm1, h_prev=h_prev, mc=kl_mc)
        else:
            kl = torch.distributions.kl.kl_divergence(q, p).sum(-1).mean()

        loss = E_nll + beta * kl
        stats = {"nll": float(E_nll.detach()), "kl": float(kl.detach()), "loss": float(loss.detach())}
        return loss, stats, h_curr

    # ---- prediction ----

    @torch.no_grad()
    def predict(
        self,
        h_prev: torch.Tensor,
        x_t: torch.Tensor,
        K: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns a *mixture* sample set:
        mu     : (K, Bflat, D_y)
        logvar : (K, Bflat, D_y)

        where Bflat = B*N_t if x_t is (B,N_t,Dx), else B if x_t is (B,Dx).
        """
        B, N_t, D_x = x_t.shape
        x_flat = flatten_time_node(x_t)  # (B*N_t, D_x)

        K = int(K)
        if K < 1:
            raise ValueError(f"K must be >= 1, got {K}")

        structured = bool(self.structured)

        # --- Branch 1: unstructured predictive via prior p(z_t|h_{t-1}) ---
        if not structured:
            p = self.prior_dist(h_prev)            # Normal over (B,z)
            z = p.sample((K,))                     # (K,B,z)  (matches old predict's sampling call)

            z_kb = z.reshape(K * B, self.z_dim)    # (K*B,z)
            theta_kb = self.hyper(z_kb)            # (K*B,P)
            theta_rep = theta_kb.repeat_interleave(N_t, dim=0)  # (K*B*N_t,P)

            x_rep = x_flat.unsqueeze(0).expand(K, B * N_t, D_x).reshape(K * B * N_t, D_x)

            if self.lt_head_only:
                mu_flat, logvar_flat = self._apply_lt_head(x_rep, theta_rep)
            else:
                mu_flat, logvar_flat = self._apply_lt_full(x_rep, theta_rep)
            logvar_flat = logvar_flat.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

            mu = mu_flat.view(K, B * N_t, self.y_dim)
            logvar = logvar_flat.view(K, B * N_t, self.y_dim)
            return mu, logvar

        # --- Branch 2: structured predictive via transition + q(z_{t-1}|h_{t-1}) ---
        if not hasattr(self, "transition"):
            raise RuntimeError("LatentTrack is structured=True but has no transition head.")

        q_tm1 = self.posterior_dist(h_prev)        # Normal over (B,z)
        z_prev = q_tm1.rsample((K,))               # (K,B,z)  (matches old predict's rsample((K,)))

        # Vectorize transition over (K*B)
        h_prev2 = h_prev.squeeze(0) if h_prev.dim() == 3 else h_prev
        h_kb = h_prev2.unsqueeze(0).expand(K, B, self.h_dim).reshape(K * B, self.h_dim)
        zprev_kb = z_prev.reshape(K * B, self.z_dim)

        mu_t, logvar_t = self.transition(h_kb, zprev_kb)          # (K*B,z)
        logvar_t = logvar_t.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)
        std_t = torch.exp(0.5 * logvar_t)

        # ---------------- FIX: match old RNG consumption ----------------
        # Old predict does, for k in range(K):
        #   z_t = p_t.rsample()  -> consumes noise of shape (B,z) per k
        # Here we generate that same sequence: K separate randn_like chunks of (B,z)
        eps_chunks = [torch.randn_like(std_t[k * B:(k + 1) * B]) for k in range(K)]  # list of (B,z)
        eps = torch.cat(eps_chunks, dim=0)  # (K*B,z)
        z_t_kb = mu_t + std_t * eps         # (K*B,z)
        # ----------------------------------------------------------------

        theta_kb = self.hyper(z_t_kb)                              # (K*B,P)
        theta_rep = theta_kb.repeat_interleave(N_t, dim=0)         # (K*B*N_t,P)

        x_rep = x_flat.unsqueeze(0).expand(K, B * N_t, D_x).reshape(K * B * N_t, D_x)

        if self.lt_head_only:
            mu_flat, logvar_flat = self._apply_lt_head(x_rep, theta_rep)
        else:
            mu_flat, logvar_flat = self._apply_lt_full(x_rep, theta_rep)
        logvar_flat = logvar_flat.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX)

        mu = mu_flat.view(K, B * N_t, self.y_dim)
        logvar = logvar_flat.view(K, B * N_t, self.y_dim)
        return mu, logvar

    @torch.no_grad()
    def update_state(self, h_prev, x_t: torch.Tensor, y_t: torch.Tensor, K: Optional[int] = 1, double: Optional[bool] = True) -> torch.Tensor:
        """
        Update recurrent state using (x_t, y_t).
        Supports:
        x_t: (B, Dx)   or (B, N, Dx)
        y_t: (B, Dy)   or (B, N, Dy)
        Returns:
        h_curr: (1, B, H)
        (K, double is ignored; kept only for interface symmetry.)
        """
        if self.enc is None or self.summ is None:
            raise RuntimeError("LatentTrack.update_state requires self.enc and self.summ to be set.")

        if x_t.dim() == 2:
            # Enc returns (B, 1, E)
            e_t = self.enc(x_t, y_t)                 # (B, 1, E)
            h_curr = self.summ(h_prev, e_t)          # (1, B, H)
            return h_curr

        if x_t.dim() != 3:
            raise ValueError(f"x_t must be (B,D) or (B,N,D). Got {tuple(x_t.shape)}")

        B, N, Dx = x_t.shape
        Dy = y_t.shape[-1]

        # x_flat = x_t.reshape(B * N, Dx)
        # y_flat = y_t.reshape(B * N, Dy)
        x_flat = flatten_time_node(x_t)
        y_flat = flatten_time_node(y_t)

        e_flat = self.enc(x_flat, y_flat)               # (B*N, 1, E)
        e_flat = e_flat.squeeze(1)                      # (B*N, E)
        e_pool = e_flat.reshape(B, N, -1).mean(dim=1)   # (B, E)

        e_t = e_pool.unsqueeze(1)                       # (B, 1, E)
        h_curr = self.summ(h_prev, e_t)                 # (1, B, H)
        return h_curr

    
    @torch.no_grad()
    def _predict_reference(
        self,
        h_prev: torch.Tensor,
        x_t: torch.Tensor,
        K: int = 1,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Returns a *mixture* sample set:
        mu      : (K, Bflat, D_y)
        logvar  : (K, Bflat, D_y)

        where Bflat = B*N_t if x_t is (B,N_t,Dx), else B if x_t is (B,Dx).
        """

        x_bnd = x_t
        B, N_t, D_x = x_bnd.shape
        # x_flat = x_bnd.reshape(B * N_t, D_x)
        x_flat = flatten_time_node(x_bnd)

        # Decide whether to use structured predictive
        structured = bool(self.structured)

        if structured:
            if not hasattr(self, "transition"):
                raise RuntimeError("LatentTrack is structured=True but has no transition head.")

        if (not structured):
            # Branch 1: unstructured predictive via prior p(z_t|h_{t-1})
            # sample K z_t, apply theta to all points
            p = self.prior_dist(h_prev)
            # p returns Normal over (B,z); sample -> (K,B,z)
            z = p.sample((K,))  # (K,B,z)

            mu_list, logvar_list = [], []
            for k in range(K):
                theta = self.hyper(z[k])  # (B,P)
                # theta_rep = theta.unsqueeze(1).expand(B, N_t, theta.shape[-1]).reshape(B * N_t, theta.shape[-1])
                theta_rep = theta.repeat_interleave(N_t, dim=0)  # (B*N_t, P)


                if self.lt_head_only:
                    mu_k, logvar_k = self._apply_lt_head(x_flat, theta_rep)
                else:
                    mu_k, logvar_k = self._apply_lt_full(x_flat, theta_rep)

                mu_list.append(mu_k)
                logvar_list.append(logvar_k.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX))

            mu = torch.stack(mu_list, dim=0)   # (K, B*N, Dy)
            logvar = torch.stack(logvar_list, dim=0) # (K, B*N, Dy)
            return mu, logvar

        # Branch 2: structured predictive (mixture via transition + q(z_{t-1}|s_{t-1}))
        q_tm1 = self.posterior_dist(h_prev)
        z_prev = q_tm1.rsample((K,))  # (K,B,z)

        mu_list, logvar_list = [], []
        for k in range(K):
            p_t = self.transition_dist(h_prev, z_prev[k])   # Normal over z_t
            z_t = p_t.rsample()                             # (B,z)
            theta = self.hyper(z_t)                         # (B,P)
            # theta_rep = theta.unsqueeze(1).expand(B, N_t, theta.shape[-1]).reshape(B * N_t, theta.shape[-1])
            theta_rep = theta.repeat_interleave(N_t, dim=0)  # (B*N_t, P)


            if self.lt_head_only:
                mu_k, logvar_k = self._apply_lt_head(x_flat, theta_rep)
            else:
                mu_k, logvar_k = self._apply_lt_full(x_flat, theta_rep)

            mu_list.append(mu_k)
            logvar_list.append(logvar_k.clamp(LOGVAR_CLAMP_MIN, LOGVAR_CLAMP_MAX))

        mu = torch.stack(mu_list, dim=0)    # (K,B*N,Dy)
        logvar = torch.stack(logvar_list, dim=0)  # (K,B*N,Dy)
        return mu, logvar


