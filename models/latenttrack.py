import torch
import torch.nn as nn
import torch.nn.functional as F
from .hypernet import HyperNet
from .heads import GaussianHead, nll_gaussian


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


def _extract_linear_shapes_from_predictor(predictor, y_dim):
    """
    Return ordered list of (in_features, out_features) for ALL Linear layers.
    The final linear must output 2*y_dim (mu, log_sigma).
    Supported:
      - nn.Sequential with Linear/ReLU/... in forward order
      - any module exposing `layer_shapes` (list of (in,out))
    """
    if hasattr(predictor, "layer_shapes"):
        shapes = list(predictor.layer_shapes)
    elif isinstance(predictor, nn.Sequential):
        shapes = []
        for m in predictor.children():
            if isinstance(m, nn.Linear):
                shapes.append((m.in_features, m.out_features))
    else:
        raise ValueError(
            "LT-full requires `predictor` to be an nn.Sequential of Linear layers "
            "or expose `layer_shapes` (list of (in,out))."
        )
    if shapes[-1][1] != 2 * y_dim:
        raise ValueError(f"Final linear must output 2*y_dim={2*y_dim}, got {shapes[-1][1]}.")
    return shapes


class LatentTrack(nn.Module):
    """
    LatentTrack with a working LT-full path:
      - prior/posterior over z_t from s_{t-1}, s_t
      - hypernet maps z_t -> ALL predictor weights/biases (full MLP)
      - ELBO step with MC over q(z_t | D_{1:t})

    LT-head code remains present but is unused when lt_head_only=False.
    """
    def __init__(self, s_dim, x_dim, y_dim, z_dim=8, K=4,
                 backbone=None, predictor=None, lt_head_only=False):
        super().__init__()
        self.z_dim, self.K, self.lt_head_only = z_dim, K, lt_head_only
        self.backbone = backbone
        self.prior = PriorHead(s_dim, z_dim)
        self.posterior = PosteriorHead(s_dim, z_dim)
        self.y_dim = y_dim
        self.x_dim = x_dim

        if lt_head_only:
            # (kept for completeness; not used in LT-full)
            assert predictor is not None, "LT-head requires a feature body as `predictor`."
            self.feature_body = predictor
            self.feat_dim = getattr(predictor, "out_feat", None)
            if self.feat_dim is None:
                raise ValueError("Provide a feature body with attribute `out_feat` (feature size).")
            final_out = 2 * y_dim
            self.out_params = self.feat_dim * final_out + final_out
            self.layer_shapes = None
        else:
            # --- LT-full: hypernet emits ALL MLP weights (including final 2*y_dim) ---
            if predictor is None:
                raise ValueError("LT-full requires a predictor template to infer layer shapes.")
            self.feature_body = None
            self.layer_shapes = _extract_linear_shapes_from_predictor(predictor, y_dim)
            # total params = sum_l (W_l + b_l)
            self.out_params = sum(out_f * in_f + out_f for (in_f, out_f) in self.layer_shapes)

        self.hyper = HyperNet(z_dim, self.out_params)

    # ----------------- distributions -----------------
    def prior_dist(self, s_prev):
        mu, log_sigma = self.prior(s_prev)
        return torch.distributions.Normal(mu, torch.exp(log_sigma))

    def posterior_dist(self, s_curr):
        mu, log_sigma = self.posterior(s_curr)
        return torch.distributions.Normal(mu, torch.exp(log_sigma))

    # ----------------- packing/apply -----------------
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

    def _unpack_full(self, theta_flat):
        """
        Unpack flat theta into batched [(W1,b1), (W2,b2), ...].
        theta_flat: (B, P); returns list of length L with W: (B,out,in), b: (B,out).
        """
        assert self.layer_shapes is not None, "LT-full requires layer_shapes."
        B, P = theta_flat.shape
        params = []
        offset = 0
        for (in_f, out_f) in self.layer_shapes:
            w_n = out_f * in_f
            W = theta_flat[:, offset:offset + w_n].view(B, out_f, in_f)
            offset += w_n
            b = theta_flat[:, offset:offset + out_f]
            offset += out_f
            params.append((W, b))
        if offset != P:
            raise RuntimeError(f"Unpack mismatch: used {offset} of {P} parameters.")
        return params

    def _apply_lt_full(self, x, theta_flat):
        """
        Apply full meta-MLP generated by hypernet to x.
        Uses ReLU between all Linear layers except the final head (which outputs 2*y_dim).
        """
        params = self._unpack_full(theta_flat)  # list of (W,b)
        h = x
        for i, (W, b) in enumerate(params):
            # h_next[b, out] = h[b, in] @ W[b, out, in]^T + b[b, out]
            h = torch.einsum('boi,bi->bo', W, h) + b
            if i < len(params) - 1:
                h = F.relu(h)
        mu, log_sigma = torch.chunk(h, 2, dim=-1)
        return mu, log_sigma.clamp(-5, 2)

    # ----------------- training step -----------------
    def elbo_step(self, s_prev, s_curr, x_t, y_t, beta=1.0, structured=False):
        q = self.posterior_dist(s_curr)  # q(z_t | D_{1:t})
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
        kl = torch.distributions.kl.kl_divergence(q, p).sum(-1).mean()
        elbo = -(E_nll + beta * kl)
        stats = {"nll": float(E_nll.detach()), "kl": float(kl.detach()), "elbo": float(elbo.detach())}
        return elbo, stats

    # ----------------- deployment -----------------
    @torch.no_grad()
    def predict_mixture(self, s_prev, x_t):
        p = self.prior_dist(s_prev)
        mus, vars_ = [], []
        for _ in range(self.K):
            z = p.sample()
            theta = self.hyper(z)
            if self.lt_head_only:
                mu, log_sigma = self._apply_lt_head(x_t, theta)
            else:
                mu, log_sigma = self._apply_lt_full(x_t, theta)
            mus.append(mu)
            vars_.append(torch.exp(2 * log_sigma))
        mu_stack = torch.stack(mus, dim=0)     # (K,B,y)
        var_stack = torch.stack(vars_, dim=0)  # (K,B,y)
        mean = mu_stack.mean(0)
        var = var_stack.mean(0) + mu_stack.var(0, unbiased=False)
        return mean, var
