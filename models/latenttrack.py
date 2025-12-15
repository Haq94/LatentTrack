import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.hypernet import HyperNet
from models.heads import GaussianHead, nll_gaussian

class PriorHead(nn.Module):
    def __init__(self, s_dim, z_dim):
        super().__init__()
        self.net = nn.Linear(s_dim, 2 * z_dim)
    def forward(self, s):
        h = self.net(s.squeeze(0) if s.dim() == 3 else s)
        mu, log_sigma = torch.chunk(h, 2, dim=-1)
        return mu, log_sigma.clamp(-4, 3)

class PosteriorHead(nn.Module):
    def __init__(self, s_dim, z_dim):
        super().__init__()
        self.net = nn.Linear(s_dim, 2 * z_dim)
    def forward(self, s):
        h = self.net(s.squeeze(0) if s.dim() == 3 else s)
        mu, log_sigma = torch.chunk(h, 2, dim=-1)
        return mu, log_sigma.clamp(-4, 3)
    
class TransitionHead(nn.Module):
    def __init__(self, s_dim, z_dim):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(s_dim + z_dim, 2 * z_dim)
        )
    def forward(self, s, z_prev):
        if s.dim() == 3: s = s.squeeze(0)
        h = self.net(torch.cat([s, z_prev], dim=-1))
        mu, log_sigma = torch.chunk(h, 2, dim=-1)
        return mu, log_sigma.clamp(-4, 3)

def _extract_linear_shapes_from_predictor(predictor, y_dim):
    """
    Return ordered list of (in_features, out_features) for ALL Linear layers.
    Final layer must output 2*y_dim (mu, log_sigma).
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

class LatentTrack(nn.Module):
    """
    LatentTrack (LT-full by default):
      - prior/posterior over z_t from s_{t-1}, s_t
      - hypernet maps z_t -> ALL predictor weights/biases (full MLP)
      - ELBO with MC over q(z_t | D_{1:t})
    """
    def __init__(self, s_dim, x_dim, y_dim, z_dim=8, K=4, hyper_hidden_dim=32,
                 backbone=None, predictor=None, lt_head_only=False, structured=False, kl_mc=1):
        super().__init__()
        self.z_dim, self.K, self.lt_head_only, self.structured = z_dim, K, lt_head_only, structured
        self.backbone = backbone
        self.posterior = PosteriorHead(s_dim, z_dim)
        if structured:
            self.kl_mc = kl_mc
            self.transition = TransitionHead(s_dim, z_dim)
        else:
            self.prior = PriorHead(s_dim, z_dim)

        self.y_dim = y_dim
        self.x_dim = x_dim

        if lt_head_only:
            # LT-head (kept for completeness)
            assert predictor is not None, "LT-head requires a feature body as `predictor`."
            self.feature_body = predictor
            self.feat_dim = getattr(predictor, "out_feat", None)
            if self.feat_dim is None:
                raise ValueError("Feature body must have attribute `out_feat` (feature size).")
            final_out = 2 * y_dim
            self.out_params = self.feat_dim * final_out + final_out
            self.layer_shapes = None
        else:
            # LT-full
            if predictor is None:
                raise ValueError("LT-full requires a predictor template to infer layer shapes.")
            self.feature_body = None
            self.layer_shapes = _extract_linear_shapes_from_predictor(predictor, y_dim)
            self.out_params = sum(out_f * in_f + out_f for (in_f, out_f) in self.layer_shapes)

        self.hyper = HyperNet(z_dim, self.out_params, hidden_dim=hyper_hidden_dim)

    # ---- dists ----
    def prior_dist(self, s_prev):
        mu, log_sigma = self.prior(s_prev)
        return torch.distributions.Normal(mu, torch.exp(log_sigma))

    def posterior_dist(self, s_curr):
        mu, log_sigma = self.posterior(s_curr)
        return torch.distributions.Normal(mu, torch.exp(log_sigma))
    
    def transition_dist(self, s_prev, z_prev):
        mu, log_sigma = self.transition(s_prev, z_prev)
        return torch.distributions.Normal(mu, torch.exp(log_sigma))

    # ---- LT-head apply ----
    def _apply_lt_head(self, x, theta_flat):
        B = x.shape[0]
        feats = self.feature_body(x)                      # (B, feat_dim)
        final_out = 2 * self.y_dim
        p_w = self.feat_dim * final_out
        W = theta_flat[:, :p_w].view(B, final_out, self.feat_dim)
        b = theta_flat[:, p_w:p_w + final_out]
        logits = torch.einsum('boi,bi->bo', W, feats) + b
        mu, log_sigma = torch.chunk(logits, 2, dim=-1)
        return mu, log_sigma.clamp(-5, 2)

    # ---- LT-full unpack & apply ----
    def _unpack_full(self, theta_flat):
        """Unpack flat theta (B, P) -> [(W1,b1),...,(WL,bL)] with W:(B,out,in), b:(B,out)."""
        assert self.layer_shapes is not None, "LT-full requires layer_shapes."
        B, P = theta_flat.shape
        params, offset = [], 0
        for (in_f, out_f) in self.layer_shapes:
            w_n = out_f * in_f
            W = theta_flat[:, offset:offset + w_n].view(B, out_f, in_f); offset += w_n
            b = theta_flat[:, offset:offset + out_f];                    offset += out_f
            params.append((W, b))
        if offset != P:
            raise RuntimeError(f"Unpack mismatch: used {offset} of {P} parameters.")
        return params

    def _apply_lt_full(self, x, theta_flat):
        """Apply meta-MLP: ReLU between layers, last layer outputs [mu, log_sigma]."""
        params = self._unpack_full(theta_flat)
        h = x
        for i, (W, b) in enumerate(params):
            h = torch.einsum('boi,bi->bo', W, h) + b  # per-sample Linear
            if i < len(params) - 1:
                h = F.relu(h)
        mu, log_sigma = torch.chunk(h, 2, dim=-1)
        return mu, log_sigma.clamp(-5, 2)

    # ---- training step ----
    def elbo_step(self, s_prev, s_curr, x_t, y_t, beta=1.0, structured=False):
        q = self.posterior_dist(s_curr)      # q(z_t | D_{1:t})
        if structured:
            kl_mc = self.kl_mc
            qm1 = self.posterior_dist(s_prev)     # q(z_{t-1} | D_{1:t-1})
        else:
            p = self.prior_dist(s_prev)      # p(z_t | D_{1:t-1})

        K = self.K
        nll_sum = 0.0
        for _ in range(K):
            z = q.rsample()                  # (B, z_dim)
            theta = self.hyper(z)            # (B, out_params)
            if self.lt_head_only:
                mu, log_sigma = self._apply_lt_head(x_t, theta)
            else:
                mu, log_sigma = self._apply_lt_full(x_t, theta)
            nll_sum = nll_sum + nll_gaussian(y_t, mu, log_sigma)

        E_nll = nll_sum / K
        if structured:
            kl = self.expected_kl_to_transition(q=q, qm1=qm1, s_prev=s_prev, mc=kl_mc)
        else:
            kl = torch.distributions.kl.kl_divergence(q, p).sum(-1).mean()
        elbo = -(E_nll + beta * kl)
        stats = {"nll": float(E_nll.detach()), "kl": float(kl.detach()), "elbo": float(elbo.detach())}
        return elbo, stats

    # ---- helper: expected KL to transition p(z_t | z_{t-1}, s_{t-1}) ----
    def expected_kl_to_transition(self, q, qm1, s_prev, mc: int):
        """
        E_{z_{t-1} ~ q_tm1}[ KL( q_t || p(· | z_{t-1}, s_prev) ) ]
        q:     Normal(...), posterior at t  = q(z_t | s_t)
        qm1:   Normal(...), posterior at t-1= q(z_{t-1} | s_{t-1})
        s_prev: [B, s_dim]
        mc:    # of z_{t-1} samples for the expectation
        """
        kl_acc = torch.zeros((), device=s_prev.device, dtype=q.loc.dtype)
        for _ in range(mc):
            z_prev = qm1.rsample()                      # [B, z_dim]
            p_t    = self.transition_dist(s_prev, z_prev) # Normal over z_t
            # KL is per-dimension; sum over z-dim, mean over batch
            kl_acc = kl_acc + torch.distributions.kl.kl_divergence(q, p_t).sum(-1).mean()
        return kl_acc / mc


    # ---- deployment ----
    @torch.no_grad()
    def predict_mixture(self, s_prev, x_t, *, use_structured_if_available=True, K=None, mc=None):
        """
        Predictive mean/var via prior sampling.
        - If a marginal prior head exists (self.prior) and use_structured_if_available=False,
        use p(z_t | s_{t-1}) (fast path).
        - Otherwise (structured mode), approximate the CK mixture by sampling
        z_{t-1} ~ q(z_{t-1} | s_{t-1}) and pushing through the transition.

        Args:
            s_prev:   [B, s_dim]
            x_t:      [B, x_dim]
            use_structured_if_available: prefer transition-based predictive when possible
            K:        number of z_t samples for mixture (defaults to self.K)
            mc:       number of z_{t-1} samples for structured predictive (defaults to self.K)
        """
        K  = K  or self.K
        mc = mc or self.K
        B  = s_prev.shape[0]

        mus, vars_ = [], []

        # Branch 1: fast marginal prior if available and allowed
        if hasattr(self, "prior") and (not use_structured_if_available):
            p = self.prior_dist(s_prev)  # p(z_t | s_{t-1})
            # Vectorized sampling: [K,B,z]
            z = p.sample((K,))
            z = z.reshape(K*B, -1)
            theta = self.hyper(z)  # [K*B, out_params]
            # Apply predictor head/full in a vectorized way
            if self.lt_head_only:
                mu, log_sigma = self._apply_lt_head(x_t.repeat(K, 1), theta)
            else:
                mu, log_sigma = self._apply_lt_full(x_t.repeat(K, 1), theta)
            mu = mu.view(K, B, -1)
            var = (2.0 * log_sigma).exp().view(K, B, -1)

        else:
            # Branch 2: structured predictive (CK mixture via transition)
            # q(z_{t-1} | s_{t-1}); detach is irrelevant under no_grad(), but mirrors training
            q_tm1 = self.posterior_dist(s_prev)
            # Sample Mc different z_{t-1}; for each, one z_t via transition (or do K each if you prefer)
            # Here we do K total z_t by pairing each z_prev with one z_t until we reach K
            z_prev = q_tm1.sample((mc,))           # [Mc,B,z]
            # If you want exactly K, tile or trim:
            if mc < K:
                reps = (K + mc - 1) // mc
                z_prev = z_prev.repeat(reps, 1, 1) # [>=K,B,z]
            z_prev = z_prev[:K]                     # [K,B,z]

            # Now transition to z_t
            mu_list, var_list = [], []
            for k in range(K):
                p_t = self.transition_dist(s_prev, z_prev[k])  # p(z_t | z_{t-1}^{(k)}, s_{t-1})
                z_t = p_t.sample()                             # [B,z]
                theta = self.hyper(z_t)
                if self.lt_head_only:
                    mu_k, log_sigma_k = self._apply_lt_head(x_t, theta)
                else:
                    mu_k, log_sigma_k = self._apply_lt_full(x_t, theta)
                mu_list.append(mu_k)
                var_list.append((2.0 * log_sigma_k).exp())
            mu = torch.stack(mu_list, dim=0)   # [K,B,y]
            var = torch.stack(var_list, dim=0) # [K,B,y]

            return mu, var

        # # Mixture-of-Gaussians predictive moments
        # mean = mu.mean(0)                               # [B,y]
        # var  = var.mean(0) + mu.var(0, unbiased=False)  # [B,y]
        # return mean, var


# ---------- __main__: regression script ----------
if __name__ == "__main__":
    # Imports
    from data.synthetic_e1 import SyntheticE1
    from models.hypernet import HyperNet
    from models.backbones.gru_summarizer import GRUSummarizer, Enc
    from torch.utils.data import DataLoader
    # Config
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x_dim, y_dim, s_dim = 1, 1, 64
    z_dim, K = 8, 4
    enc_dim = 32
    T = 12000
    epochs = 1
    lr = 2e-3
    grad_clip = 1.0

    torch.manual_seed(0)

    # Data (batch_size=1 to keep a clean causal state)
    ds = SyntheticE1(T=T, seed=0)
    loader = DataLoader(ds, batch_size=1, num_workers=0)

    # Encoder + Summarizer
    enc = Enc(x_dim=x_dim, y_dim=y_dim, enc_dim=enc_dim).to(device)
    summ = GRUSummarizer(in_dim=enc_dim, hidden_dim=s_dim).to(device)

    # Predictor template for LT-full (end with 2*y outputs)
    predictor_template = nn.Sequential(
        nn.Linear(x_dim, 64), nn.ReLU(),
        nn.Linear(64, 64),    nn.ReLU(),
        nn.Linear(64, 2 * y_dim)
    )

    # LatentTrack
    lt = LatentTrack(s_dim=s_dim, x_dim=x_dim, y_dim=y_dim,
                     z_dim=z_dim, K=K, predictor=predictor_template).to(device)

    # Optimizer (train amortized inference + hypernet + heads)
    opt = torch.optim.Adam(list(enc.parameters()) +
                           list(summ.parameters()) +
                           list(lt.parameters()), lr=lr)

    # Training loop (online, single-step ELBO; detach state to avoid unbounded graphs)
    for epoch in range(1, epochs + 1):
        lt.train(); enc.train(); summ.train()
        s_prev = None
        running = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        steps = 0

        for x, y, t in loader:
            x, y = x.to(device), y.to(device)
            # amortized posterior update using (x_t, y_t)
            e_t = enc(x, y)                # (B=1, 1, enc_dim)
            s_curr = summ(s_prev, e_t)     # (1, B=1, s_dim)

            elbo, stats = lt.elbo_step(
                s_prev = (s_prev.detach() if s_prev is not None else summ.init_state(1, device=device)),
                s_curr = s_curr,
                x_t = x,
                y_t = y,
                beta = 1.0
            )

            opt.zero_grad()
            (-elbo).backward()             # maximize ELBO
            nn.utils.clip_grad_norm_(list(enc.parameters()) + list(summ.parameters()) + list(lt.parameters()), grad_clip)
            opt.step()

            # advance state (stop gradients through time)
            s_prev = s_curr.detach()

            # log
            for k in running: running[k] += stats[k]
            steps += 1
            if steps % 500 == 0:
                print(f"[epoch {epoch} step {steps}] "
                      f"ELBO {running['elbo']/steps:.4f} | NLL {running['nll']/steps:.4f} | KL {running['kl']/steps:.4f}")

        print(f"[epoch {epoch} done] "
              f"ELBO {running['elbo']/steps:.4f} | NLL {running['nll']/steps:.4f} | KL {running['kl']/steps:.4f}")

    # Quick predictive sanity on a fresh stream
    lt.eval(); enc.eval(); summ.eval()
    test_loader = DataLoader(SyntheticE1(T=1000, seed=123), batch_size=1, num_workers=0)
    s_prev = None
    mse_sum = 0.0; n = 0
    with torch.no_grad():
        for x, y, t in test_loader:
            x, y = x.to(device), y.to(device)
            # use prior for deployment
            if s_prev is None: s_prev = summ.init_state(1, device=device)
            mean, var = lt.predict_mixture(s_prev, x)
            mse_sum += F.mse_loss(mean, y).item()
            # roll state using (x,y) to keep the filter warm
            s_prev = summ(s_prev, enc(x, y))
            n += 1
    print(f"[test] MSE: {mse_sum / max(1,n):.4f}")