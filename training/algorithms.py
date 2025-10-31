
import time
from dataclasses import dataclass
from typing import Iterator, Dict, Any, Optional, Tuple, List

import torch
from torch import nn


# -----------------------------
# Credit weighting helpers
# -----------------------------

def fixed_recency_weights(tmin: int, tmax: int, lam: float = 1.0) -> List[float]:
    '''
    Return a list of weights [w_tau] for tau in [tmin, tmax], with w_tau = lam ** (tmax - tau).
    lam in (0,1] emphasizes recency; lam=1 makes uniform weights.
    '''
    assert 0 < lam <= 1.0
    return [lam ** (tmax - tau) for tau in range(tmin, tmax + 1)]


class SurpriseEMA:
    '''Simple EMA tracker for NLL to support "surprise-aware" weights.'''
    def __init__(self, alpha: float = 0.05):
        self.alpha = alpha
        self.ema = None

    def update(self, value: float) -> float:
        if self.ema is None:
            self.ema = value
        else:
            self.ema = (1 - self.alpha) * self.ema + self.alpha * value
        return self.ema

def surprise_aware_weights(
    tmin: int, tmax: int, nll_list: List[float], ema_obj: SurpriseEMA,
    lam: float = 1.0, alpha: float = 1.0
) -> List[float]:
    '''
    w_tau = lam^(tmax - tau) * exp( alpha * max(NLL_tau - EMA_NLL_tau, 0) )
    We pass in the nll_list for the window so the EMA can be rolled causally.
    '''
    ws = []
    # Roll a causal EMA across the window (no peeking forward from each tau)
    ema_val = None if ema_obj.ema is None else float(ema_obj.ema)
    for idx, tau in enumerate(range(tmin, tmax + 1)):
        nll_tau = float(nll_list[idx])
        if ema_val is None:
            ema_val = nll_tau
        else:
            ema_val = (1 - ema_obj.alpha) * ema_val + ema_obj.alpha * nll_tau
        surprise = max(nll_tau - ema_val, 0.0)
        w = (lam ** (tmax - tau)) * torch.exp(torch.tensor(alpha * surprise)).item()
        ws.append(w)
    # Update the external EMA with the last value so it remains causal across windows
    ema_obj.ema = ema_val
    return ws


# -----------------------------
# Config
# -----------------------------

@dataclass
class WindowCfg:
    # Window size and stride (in steps)
    W: int = 256
    S: int = 1  # update stride (Algorithm 1 recompute cadence, or chunk/micro cadence)
    # Weighting scheme
    weighting: str = "fixed_recency"  # or "surprise_aware"
    recency_lambda: float = 1.0
    surprise_alpha: float = 1.0
    ema_alpha: float = 0.05
    # ELBO
    structured_kl: bool = False  # False -> unstructured (marginal prior KL), True -> structured (expected transition KL)
    beta: float = 1.0
    # Mixture samples (also lives in model; here for convenience and logging)
    K: int = 4
    # Gradient clipping
    grad_clip: float = 1.0


# -----------------------------
# Trainer implementing Algorithms 1, 3, 4
# -----------------------------

class LTTrainer:
    '''
    Implements:
      - Algorithm 1 (Exact rolling-window recompute)
      - Algorithm 3 (Chunk stride with partial TBPTT)
      - Algorithm 4 (Approx stride micro-steps + window-end TBPTT)
    The ELBO calculation is delegated to model.elbo_step(..., structured=cfg.structured_kl).
    '''
    def __init__(
        self,
        model: nn.Module,
        encoder: nn.Module,
        summarizer: nn.Module,
        optimizer: torch.optim.Optimizer,
        device: str,
        cfg: WindowCfg,
    ):
        self.model = model
        self.enc = encoder
        self.summ = summarizer
        self.opt = optimizer
        self.device = device
        self.cfg = cfg
        self._nll_ema = SurpriseEMA(alpha=cfg.ema_alpha)

    # --------- Common helpers ---------

    @torch.no_grad()
    def _advance_detached(self, s_det: Optional[torch.Tensor], D):
        '''Advance the summarizer one step without keeping graph; return new detached state and cached encodings.'''
        x_t, y_t, _ = D
        x_t, y_t = x_t.to(self.device), y_t.to(self.device)
        e_t = self.enc(x_t, y_t)  # (B, enc_dim)
        if s_det is None:
            # Initialize summarizer state for batch size=1
            s_det = self.summ.init_state(batch_size=x_t.shape[0], device=self.device)
        s_det = self.summ(s_det, e_t)
        s_det = s_det.detach()
        return s_det, (x_t, y_t, e_t)

    def _compute_window_objective(
        self,
        stream_buffer: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        s_start: torch.Tensor,
        beta_t: float,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        '''
        Rebuild a fresh graph over the current window [tmin..t] using s_start as the initial state (detached).
        Returns (loss_to_minimize = -normalized_weighted_elbo, stats_dict averaged).
        '''
        tlen = len(stream_buffer)
        s_prev = s_start  # this is s_{tmin-1} (detached)
        L_terms = []
        nll_list = []
        kl_list = []

        # First pass: compute per-step L_tau so we can derive surprise-aware weights if requested
        for idx in range(tlen):
            x_tau, y_tau, e_tau = stream_buffer[idx]

            # Build s_curr = h(s_prev, e_tau) with graph
            s_curr = self.summ(s_prev, e_tau)

            # --- Correct: pass s_prev (before update) and s_curr (after update) ---
            elbo_tau, stats_tau = self.model.elbo_step(
                s_prev=s_prev,
                s_curr=s_curr,
                x_t=x_tau,
                y_t=y_tau,
                beta=beta_t,
                structured=self.cfg.structured_kl,
            )

            L_terms.append(elbo_tau)
            nll_list.append(float(stats_tau["nll"]))
            kl_list.append(float(stats_tau["kl"]))

            # advance for next step
            s_prev = s_curr

        # Credit weights (detached)
        if self.cfg.weighting == "fixed_recency":
            weights = fixed_recency_weights(1, tlen, lam=self.cfg.recency_lambda)
        elif self.cfg.weighting == "surprise_aware":
            weights = surprise_aware_weights(1, tlen, nll_list, self._nll_ema,
                                             lam=self.cfg.recency_lambda, alpha=self.cfg.surprise_alpha)
        else:
            raise ValueError(f"Unknown weighting: {self.cfg.weighting}")

        w = torch.tensor(weights, device=self.device, dtype=L_terms[0].dtype).detach()
        Z = torch.clamp(w.sum(), min=1e-8)
        L_stack = torch.stack(L_terms)  # shape (tlen,)
        L_window = (w * L_stack).sum() / Z  # normalized weighted ELBO
        loss = -L_window  # minimize negative ELBO

        # Stats (averages over window for logging)
        stats = {
            "nll": float(sum(nll_list) / max(1, len(nll_list))),
            "kl": float(sum(kl_list) / max(1, len(kl_list))),
            "elbo": float(L_window.detach().item()),
        }
        return loss, stats

    # --------- Algorithm 1: Exact Rolling-Window ---------

    def train_exact_window(self, stream_iter: Iterator, steps: int) -> Dict[str, Any]:
        '''
        Every S steps: recompute the last W steps under current parameters (fresh graph),
        backprop the normalized, weighted sum. Maintains a ring buffer of detached states/encodings.
        '''
        t0 = time.time()
        self.model.train(); self.enc.train(); self.summ.train()

        W, S = self.cfg.W, self.cfg.S
        buffer: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []  # [(x_t, y_t, e_t)]
        s_det: Optional[torch.Tensor] = None
        s_det_ring: List[torch.Tensor] = []  # store detached states per step to get s_{tmin-1}

        logs = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        count = 0

        for step, D in zip(range(1, steps + 1), stream_iter):
            # Advance detached state and cache encodings
            s_det, triplet = self._advance_detached(s_det, D)
            buffer.append(tuple(t.to(self.device) if isinstance(t, torch.Tensor) else t for t in triplet))
            s_det_ring.append(s_det.clone().detach())
            if len(buffer) > W:
                buffer.pop(0)
                s_det_ring.pop(0)

            # Recompute and update every S steps
            if (step % S == 0) or (step == steps):
                # Initial state for window start is s_{tmin-1}; if none, create fresh
                s_start = s_det_ring[0] if len(s_det_ring) > 0 else self.summ.init_state(1, device=self.device)
                loss, stats = self._compute_window_objective(buffer, s_start.detach(), beta_t=self.cfg.beta)

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.cfg.grad_clip is not None and self.cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm__(
                        list(self.model.parameters()) + list(self.enc.parameters()) + list(self.summ.parameters()),
                        self.cfg.grad_clip
                    )
                self.opt.step()

                for k in logs: logs[k] += stats[k]
                count += 1

        logs = {k: (v / max(1, count)) for k, v in logs.items()}
        logs["train_sec"] = time.time() - t0
        return logs

    # --------- Algorithm 3: Chunk Stride (partial-window TBPTT) ---------

    def train_chunk_stride(self, stream_iter: Iterator, steps: int) -> Dict[str, Any]:
        '''
        Accumulate weighted losses online within a window; at stride boundaries take an optimizer
        step and reset accumulators; at window end do a final TBPTT step.
        '''
        t0 = time.time()
        self.model.train(); self.enc.train(); self.summ.train()

        W, S = self.cfg.W, self.cfg.S
        s_prev = None
        t_in_window = 0
        Lacc = 0.0
        Z = 0.0

        logs = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        count = 0
        window_stats_acc = {"nll": 0.0, "kl": 0.0}
        window_n = 0
        nll_for_weights: List[float] = []

        for step, D in zip(range(1, steps + 1), stream_iter):
            x_t, y_t, _ = D
            x_t, y_t = x_t.to(self.device), y_t.to(self.device)
            if s_prev is None:
                s_prev = self.summ.init_state(batch_size=x_t.shape[0], device=self.device)

            # Forward one step with graph
            e_t = self.enc(x_t, y_t)
            s_curr = self.summ(s_prev, e_t)

            elbo_t, stats_t = self.model.elbo_step(
                s_prev=s_prev, s_curr=s_curr, x_t=x_t, y_t=y_t,
                beta=self.cfg.beta, structured=self.cfg.structured_kl
            )
            # Accumulate stats
            window_stats_acc["nll"] += float(stats_t["nll"])
            window_stats_acc["kl"] += float(stats_t["kl"])
            window_n += 1
            nll_for_weights.append(float(stats_t["nll"]))

            # Update weights for current window [1..t_in_window+1]
            t_in_window += 1
            if self.cfg.weighting == "fixed_recency":
                weights = fixed_recency_weights(1, t_in_window, lam=self.cfg.recency_lambda)
            elif self.cfg.weighting == "surprise_aware":
                weights = surprise_aware_weights(1, t_in_window, nll_for_weights, self._nll_ema,
                                                 lam=self.cfg.recency_lambda, alpha=self.cfg.surprise_alpha)
            else:
                raise ValueError(f"Unknown weighting: {self.cfg.weighting}")
            w_last = weights[-1]  # weight for current tau=t
            w_last = torch.tensor(w_last, device=self.device, dtype=elbo_t.dtype).detach()

            # Update accumulators
            if isinstance(Lacc, float):
                Lacc = w_last * elbo_t
            else:
                Lacc = Lacc + w_last * elbo_t
            Z = Z + w_last.item()

            # Stride update on partial chunk (not at the end of the window)
            if (t_in_window % S == 0) and (t_in_window < W):
                loss = -(Lacc / max(Z, 1e-8))
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.cfg.grad_clip is not None and self.cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm__(
                        list(self.model.parameters()) + list(self.enc.parameters()) + list(self.summ.parameters()),
                        self.cfg.grad_clip
                    )
                self.opt.step()
                # Reset accumulators (start a new chunk within the window)
                Lacc = 0.0
                Z = 0.0

            # End of window => final TBPTT step, then detach state and start a new window
            if (t_in_window == W) or (step == steps):
                loss = -(Lacc / max(Z, 1e-8))
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.cfg.grad_clip is not None and self.cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm__(
                        list(self.model.parameters()) + list(self.enc.parameters()) + list(self.summ.parameters()),
                        self.cfg.grad_clip
                    )
                self.opt.step()
                # Log window stats
                elbo_avg = float((Lacc / max(Z, 1e-8)).detach().item()) if not isinstance(Lacc, float) else 0.0
                logs["elbo"] += elbo_avg
                logs["nll"] += window_stats_acc["nll"] / max(1, window_n)
                logs["kl"] += window_stats_acc["kl"] / max(1, window_n)
                count += 1

                # Reset window
                s_prev = s_curr.detach()
                t_in_window = 0
                Lacc = 0.0
                Z = 0.0
                window_stats_acc = {"nll": 0.0, "kl": 0.0}
                window_n = 0
                nll_for_weights = []

        logs = {k: (v / max(1, count)) for k, v in logs.items()}
        logs["train_sec"] = time.time() - t0
        return logs

    # --------- Algorithm 4: Approx Stride (micro-steps + window-end TBPTT) ---------

    def train_approx_stride(self, stream_iter: Iterator, steps: int) -> Dict[str, Any]:
        '''
        Take cheap micro-updates every S steps by treating s_{t-1} as detached for that step (short horizon);
        once per window: recompute last W and do TBPTT to correct bias.
        '''
        t0 = time.time()
        self.model.train(); self.enc.train(); self.summ.train()

        W, S = self.cfg.W, self.cfg.S

        # Ring buffer for window-end recompute
        buffer: List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        s_det: Optional[torch.Tensor] = None
        s_det_ring: List[torch.Tensor] = []

        logs = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        count = 0

        for step, D in zip(range(1, steps + 1), stream_iter):
            # Always maintain the detached buffer/state for later TBPTT
            s_det, triplet = self._advance_detached(s_det, D)
            buffer.append(tuple(t.to(self.device) if isinstance(t, torch.Tensor) else t for t in triplet))
            s_det_ring.append(s_det.clone().detach())
            if len(buffer) > W:
                buffer.pop(0)
                s_det_ring.pop(0)

            # Micro-step every S steps (short-horizon, treat s_{t-1} as detached just for this step)
            if (step % S == 0) and (len(buffer) < W):
                x_t, y_t, e_t = buffer[-1]
                s_prev = s_det_ring[-2] if len(s_det_ring) >= 2 else self.summ.init_state(1, device=self.device)
                s_prev = s_prev.detach()
                s_curr = self.summ(s_prev, e_t)  # build a small graph for current transition

                elbo_t, stats_t = self.model.elbo_step(
                    s_prev=s_prev, s_curr=s_curr, x_t=x_t, y_t=y_t,
                    beta=self.cfg.beta, structured=self.cfg.structured_kl
                )
                loss = -elbo_t
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.cfg.grad_clip is not None and self.cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm__(
                        list(self.model.parameters()) + list(self.enc.parameters()) + list(self.summ.parameters()),
                        self.cfg.grad_clip
                    )
                self.opt.step()

            # At window end (or last step): recompute the window and do proper TBPTT
            if (len(buffer) == W) or (step == steps):
                s_start = s_det_ring[0] if len(s_det_ring) > 0 else self.summ.init_state(1, device=self.device)
                loss, stats = self._compute_window_objective(buffer, s_start.detach(), beta_t=self.cfg.beta)

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                if self.cfg.grad_clip is not None and self.cfg.grad_clip > 0:
                    nn.utils.clip_grad_norm__(
                        list(self.model.parameters()) + list(self.enc.parameters()) + list(self.summ.parameters()),
                        self.cfg.grad_clip
                    )
                self.opt.step()

                for k in logs: logs[k] += stats[k]
                count += 1

        logs = {k: (v / max(1, count)) for k, v in logs.items()}
        logs["train_sec"] = time.time() - t0
        return logs
