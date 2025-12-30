import torch
import math

class WindowWeighter:
    """
    Baseline analogue of LatentTrack's window weighting:
      - weighting: "uniform" | "fixed_recency" | "surprise"
      - recency_lambda (λ): recency decay
      - surprise_alpha (α): how strongly surprise affects weight
      - ema_alpha: EMA smoothing for prefix NLL
    """

    def __init__(self, weighting="uniform", recency_lambda=1.0,
                 surprise_alpha=1.0, ema_alpha=0.9, double=True):
        self.weighting = (weighting or "uniform").lower()
        self.recency_lambda = float(recency_lambda)
        self.surprise_alpha = float(surprise_alpha)
        self.ema_alpha = float(ema_alpha)
        self.ema_prefix = None  # scalar float
        self.dtype = torch.float64 if double else torch.float32

    def compute_weights(self, nll_list: torch.Tensor) -> torch.Tensor:
        """
        nll_list: tensor [L] of per-step NLLs for a window.
        Returns weights [L] (unnormalized).
        """
        device = nll_list.device
        L = int(nll_list.numel())
        if L == 0:
            return torch.empty(0, device=device, dtype=self.dtype)

        mode = self.weighting
        lam = self.recency_lambda
        lam = 1.0 if lam <= 0.0 else lam

        # uniform (no need to read nll at all)
        if mode == "uniform":
            return torch.ones(L, device=device, dtype=self.dtype)

        # fixed recency: w_j = λ^(L-1-j)  (no need to read nll at all)
        if mode == "fixed_recency":
            # vectorized on torch side
            exps = torch.arange(L - 1, -1, -1, device=device, dtype=self.dtype)
            return (torch.tensor(lam, device=device, dtype=self.dtype) ** exps)

        # surprise weighting (needs scalars; keep existing logic)
        alpha = self.surprise_alpha
        ema_a = self.ema_alpha

        nll_seq = [float(v) for v in nll_list.detach().reshape(-1)]
        eps = 1e-12
        log_ws = []
        log_lam = 0.0 if abs(lam - 1.0) < 1e-12 else math.log(max(lam, eps))

        ema = self.ema_prefix if self.ema_prefix is not None else nll_seq[0]

        for j, nll in enumerate(nll_seq):
            surprise = nll - ema
            if surprise < 0.0:
                surprise = 0.0

            log_decay = (L - 1 - j) * log_lam
            log_wj = log_decay + alpha * surprise
            log_ws.append(log_wj)

            ema = ema_a * ema + (1.0 - ema_a) * nll

        self.ema_prefix = ema

        m = max(log_ws)
        ws = [math.exp(lw - m) for lw in log_ws]
        return torch.tensor(ws, device=device, dtype=self.dtype)
    

    def reset(self):
        self.ema_prefix = None

    # def compute_weights(self, nll_list: torch.Tensor) -> torch.Tensor:
    #     """
    #     nll_list: tensor [L] of per-step NLLs for a window.
    #     Returns detached weights [L] (unnormalized).
    #     """
    #     device = nll_list.device
    #     nll_seq = [float(v) for v in nll_list.detach().reshape(-1)]
    #     L = len(nll_seq)
    #     if L == 0:
    #         return torch.empty(0, device=device, dtype=self.dtype)

    #     mode = self.weighting
    #     lam = self.recency_lambda
    #     lam = 1.0 if lam <= 0.0 else lam
    #     alpha = self.surprise_alpha
    #     ema_a = self.ema_alpha

    #     # uniform
    #     if mode == "uniform":
    #         return torch.ones(L, device=device, dtype=self.dtype)

    #     # fixed recency: w_j = λ^(L-1-j)
    #     if mode == "fixed_recency":
    #         ws = [lam ** (L - 1 - j) for j in range(L)]
    #         return torch.tensor(ws, device=device, dtype=self.dtype)

    #     # surprise weighting
    #     eps = 1e-12
    #     log_ws = []
    #     log_lam = 0.0 if abs(lam - 1.0) < 1e-12 else math.log(max(lam, eps))

    #     # initialize EMA from prefix or first NLL
    #     ema = self.ema_prefix if self.ema_prefix is not None else nll_seq[0]

    #     for j, nll in enumerate(nll_seq):
    #         # surprise = max(nll - ema, 0)
    #         surprise = nll - ema
    #         if surprise < 0.0:
    #             surprise = 0.0

    #         log_decay = (L - 1 - j) * log_lam
    #         log_wj = log_decay + alpha * surprise
    #         log_ws.append(log_wj)

    #         # update EMA causally within window
    #         ema = ema_a * ema + (1.0 - ema_a) * nll

    #     # store EMA after full window as new prefix
    #     self.ema_prefix = ema

    #     # log-sum-exp normalize for numerical stability
    #     m = max(log_ws)
    #     ws = [math.exp(lw - m) for lw in log_ws]
    #     return torch.tensor(ws, device=device, dtype=self.dtype)
