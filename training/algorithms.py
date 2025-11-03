# algorithms.py
# LatentTrack trainers: Exact Window, Chunk TBPTT, Approx+Corrective TBPTT
# Fixes stale-encoding by buffering raw (x,y) only and re-encoding with current weights.

import math
from dataclasses import dataclass, field
from typing import Iterable, List, Optional, Tuple, Dict, Any

import torch
from torch import nn


@dataclass
class TrainerCfg:
    # ---- fields expected by your CLI / call-site ----
    W: int = 256                      # window length (legacy name)
    S: int = 32                       # stride (legacy name)
    weighting: str = "uniform"        # placeholder for future loss weighting schemes
    recency_lambda: float = 0.0       # optional decay param (unused by core trainers)
    surprise_alpha: float = 0.0       # optional surprise weighting (unused by core trainers)
    ema_alpha: float = 0.0            # optional EMA smoothing (unused by core trainers)
    structured_kl: bool = False
    kl_mc: int = 3                    # Number of samples used to calculate the kl-div in the structured ELBO
    beta: float = 1.0
    K: int = 8                        # number of mixture samples used by model
    grad_clip: Optional[float] = 1.0

    # ---- common trainer knobs ----
    epochs: int = 1
    chunk_len: int = 256              # for chunk TBPTT
    log_every: int = 50
    device: str = "cuda"

    # ---- derived mirrors used internally by trainers ----
    window: int = field(init=False)   # mirrors W
    stride: int = field(init=False)   # mirrors S

    def __post_init__(self):
        # Map legacy names to internal names
        self.window = int(self.W)
        self.stride = int(self.S)

        # Be tolerant of stringy booleans from argparse
        if isinstance(self.structured_kl, str):
            self.structured_kl = self.structured_kl.strip().lower() in ("1","true","yes","y")



class LatentTrackTrainer:
    """
    Expects:
      - self.enc(x_t, y_t) -> e_t
      - self.summ(s_prev, e_t) -> s_curr  (with .init_state(B, device))
      - self.model.elbo_step(s_prev, s_curr, x_t, y_t, beta, structured) -> (elbo, stats)
        * elbo: scalar tensor (maximize). We'll minimize -elbo.
        * stats: dict with 'nll', 'kl', 'elbo' floats (for logging)
    """

    def __init__(
        self,
        model: nn.Module,
        enc: nn.Module,
        summ: nn.Module,
        optimizer: torch.optim.Optimizer,
        cfg: TrainerCfg,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.enc = enc
        self.summ = summ
        self.opt = optimizer
        self.cfg = cfg
        self.device = torch.device(device or cfg.device)

        for m in (self.model, self.enc, self.summ):
            m.to(self.device)

    # ---------- helpers ----------

    @torch.no_grad()
    def _advance_detached_raw(
        self,
        s_det: Optional[torch.Tensor],
        sample: Tuple[torch.Tensor, torch.Tensor, Any],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        Advance a detached running state with CURRENT weights.
        Store RAW (x,y) only in the stream buffer (no cached e_t).
        """
        x_t, y_t, _ = sample
        x_t = x_t.to(self.device)
        y_t = y_t.to(self.device)

        if s_det is None:
            B = x_t.shape[0]
            s_det = self.summ.init_state(batch_size=B, device=self.device)

        e_t = self.enc(x_t, y_t)            # no grad due to no_grad() context
        s_det = self.summ(s_det, e_t).detach()
        return s_det, (x_t, y_t)

    @torch.no_grad()
    def _rebuild_detached_ring(
        self, buffer_xy: List[Tuple[torch.Tensor, torch.Tensor]]
    ) -> List[torch.Tensor]:
        """
        Recompute detached prefix states for the entire active buffer using CURRENT weights.
        Called after any optimizer step that updated parameters over the window.
        """
        s_ring: List[torch.Tensor] = []
        s_det: Optional[torch.Tensor] = None
        for x_t, y_t in buffer_xy:
            if s_det is None:
                s_det = self.summ.init_state(batch_size=x_t.shape[0], device=self.device)
            e_t = self.enc(x_t, y_t)
            s_det = self.summ(s_det, e_t).detach()
            s_ring.append(s_det.clone().detach())
        return s_ring
    
    @torch.no_grad()
    def _advance_prefix_on_pop(self, s_prefix: torch.Tensor,
                            x_old: torch.Tensor, y_old: torch.Tensor) -> torch.Tensor:
        """
        Advance the detached prefix state by exactly one popped sample and
        update the causal EMA prefix (for surprise weights) with that sample's NLL.
        """
        e_old = self.enc(x_old, y_old)
        s_next = self.summ(s_prefix, e_old).detach()

        # Update EMA only if surprise weighting is active
        if (self.cfg.weighting or "").lower() == "surprise" and self.cfg.ema_alpha > 0.0:
            # reuse model's per-step stats to get NLL of the popped item
            elbo_old, stats_old = self.model.elbo_step(
                s_prev=s_prefix, s_curr=s_next, x_t=x_old, y_t=y_old,
                beta=self.cfg.beta, structured=self.cfg.structured_kl
            )
            nll_old = float(stats_old.get("nll", 0.0))
            if getattr(self, "ema_prefix", None) is None:
                self.ema_prefix = nll_old
            else:
                self.ema_prefix = (1.0 - self.cfg.ema_alpha) * self.ema_prefix + self.cfg.ema_alpha * nll_old

        return s_next

    def _compute_window_objective(
        self,
        buffer_xy: List[Tuple[torch.Tensor, torch.Tensor]],
        s_start: Optional[torch.Tensor],
        beta_t: float,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Build computation graph over the active window with CURRENT weights:
        re-encode each (x,y), roll summarizer, accumulate ELBO.
        Returns (loss_to_minimize, stats).
        """
        if s_start is None:
            # Initialize from batch size of first element
            B = buffer_xy[0][0].shape[0]
            s_prev = self.summ.init_state(B, device=self.device)
        else:
            s_prev = s_start

        elbos: List[torch.Tensor] = []
        nlls: List[float] = []
        kls: List[float] = []

        for (x_tau, y_tau) in buffer_xy:
            # Re-encode with graph
            e_tau = self.enc(x_tau, y_tau)
            s_curr = self.summ(s_prev, e_tau)

            elbo_tau, stats_tau = self.model.elbo_step(
                s_prev=s_prev,
                s_curr=s_curr,
                x_t=x_tau,
                y_t=y_tau,
                beta=beta_t,
                structured=self.cfg.structured_kl,
            )
            elbos.append(elbo_tau)
            nlls.append(float(stats_tau.get("nll", 0.0)))
            kls.append(float(stats_tau.get("kl", 0.0)))

            s_prev = s_curr

        elbos_t = torch.stack(elbos)                                 # [L]
        nlls_t  = torch.tensor(nlls, device=elbos_t.device)          # [L]

        w = self._compute_window_weights(nlls_t)                     # [L] detached
        den = torch.clamp(w.sum(), min=1e-8)
        total_elbo = (w * elbos_t).sum() / den
        loss = -total_elbo

        stats = {
            "nll": float(sum(nlls) / max(1, len(nlls))),
            "kl": float(sum(kls) / max(1, len(kls))),
            "elbo": float(total_elbo.detach()),
        }
        return loss, stats

    def _compute_window_weights(self, nll_list: torch.Tensor) -> torch.Tensor:
        """
        Compute detached causal weights w (len L) for the current window using self.cfg:
        - cfg.weighting: "uniform" | "fixed_recency" | "surprise"
        - cfg.recency_lambda (λ), cfg.surprise_alpha (α), cfg.ema_alpha
        - self.ema_prefix: EMA right BEFORE the window (t_min-1), used for "surprise".
        Returns raw (unnormalized) weights; normalize at aggregation site.
        """
        device = nll_list.device
        nll_seq = [float(v) for v in nll_list.detach().reshape(-1)]
        L = len(nll_seq)
        if L == 0:
            return torch.empty(0, device=device)

        mode = (self.cfg.weighting or "uniform").lower()

        # λ in (0,1]; if user left λ=0 (default), treat as 1.0 (no recency decay)
        lam = float(self.cfg.recency_lambda)
        lam = 1.0 if lam <= 0.0 else lam

        alpha = float(self.cfg.surprise_alpha)
        ema_a = float(self.cfg.ema_alpha)

        w = []

        if mode == "uniform":
            w = [1.0] * L

        elif mode == "fixed_recency":
            for j in range(L):                     # j=0 oldest ... j=L-1 most recent
                w.append(lam ** (L - 1 - j))

        elif mode == "surprise":
            # small number
            eps   = 1e-12

            L = len(nll_seq)
            w = []

            # initialize EMA from prefix if available
            ema = float(self.ema_prefix) if getattr(self, "ema_prefix", None) is not None else float(nll_seq[0])

            # 1) collect log-weights safely
            log_ws = []
            log_lam = 0.0 if abs(lam - 1.0) < 1e-12 else math.log(max(lam, eps))
            for j, nll in enumerate(nll_seq):
                # causal surprise
                surprise = nll - ema
                if surprise < 0.0:
                    surprise = 0.0
                # optionally clip extreme surprises (defensive; rarely needed with log-sum-exp)
                # s_clip = 50.0 / max(alpha, eps)  # ~exp(50) cap if you want
                # surprise = min(surprise, s_clip)

                # recency decay in log-space
                # decay = lam ** (L - 1 - j)  =>  log_decay = (L-1-j) * log(lam)
                log_decay = (L - 1 - j) * log_lam

                # raw log-weight
                log_wj = log_decay + alpha * surprise
                log_ws.append(log_wj)

                # advance EMA causally
                ema = (1.0 - ema_a) * ema + ema_a * nll

            # 2) stabilize: subtract max then exp (log-sum-exp)
            m = max(log_ws)
            w = [math.exp(lw - m) for lw in log_ws]

            # (optional) carry EMA across windows
            self.ema_prefix = ema

        else:
            w = [1.0] * L  # fallback

        return torch.tensor(w, device=device, dtype=torch.float32).detach()

    def _clip_and_step(self):
        if self.cfg.grad_clip is not None:
            torch.nn.utils.clip_grad_norm_(
                list(self.model.parameters()) + list(self.enc.parameters()) + list(self.summ.parameters()),
                self.cfg.grad_clip,
            )
        self.opt.step()

# ---------- Algorithm 1: Exact Window (stride-gated, no redundant rebuilds) ----------

    def train_exact_window(
        self,
        loader: Iterable[Tuple[torch.Tensor, torch.Tensor, Any]],
        steps: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Maintain:
        - buffer_xy: FIFO of last W raw pairs (x,y).
        - s_prefix: detached state BEFORE buffer[0] (i.e., at t_min - 1).

        For each new sample:
        * push (x,y). If buffer exceeds W, pop oldest and advance s_prefix by that one
            popped sample using current weights under no_grad().
        Every S steps (or at stream end):
        * rebuild the window graph once from s_prefix across buffer_xy, backprop, step.
        We do NOT rebuild states again after the optimizer step.
        """
        self.model.train(); self.enc.train(); self.summ.train()

        W = int(self.cfg.window)
        S = int(self.cfg.stride)
        assert W >= 1 and S >= 1

        buffer_xy: List[Tuple[torch.Tensor, torch.Tensor]] = []
        s_prefix: Optional[torch.Tensor] = None  # detached state BEFORE buffer[0]

        agg = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        count_updates = 0
        step = 0

        for epoch in range(self.cfg.epochs):
            for D in loader:
                step += 1
                if steps is not None and step > steps:
                    break

                # 1) append RAW (x,y). do NOT cache encodings.
                x_t, y_t, _ = D
                x_t = x_t.to(self.device)
                y_t = y_t.to(self.device)
                buffer_xy.append((x_t, y_t))

                # initialize s_prefix lazily to the "pre-window" state
                if s_prefix is None:
                    s_prefix = self.summ.init_state(batch_size=x_t.shape[0], device=self.device)

                # 2) if window overflow, pop oldest and advance s_prefix by exactly that sample
                if len(buffer_xy) > W:
                    x_old, y_old = buffer_xy.pop(0)
                    s_prefix = self._advance_prefix_on_pop(s_prefix, x_old, y_old)

                # 3) stride-gated update (also update at stream end)
                do_update = (step % S == 0) or (steps is not None and step == steps)
                if not do_update:
                    continue

                if len(buffer_xy) == 0:
                    continue  # nothing to optimize yet

                # build graph from s_prefix across buffer_xy with current weights
                s_start = s_prefix.detach() if s_prefix is not None else self.summ.init_state(
                    batch_size=buffer_xy[0][0].shape[0], device=self.device
                )

                loss, stats = self._compute_window_objective(
                    buffer_xy, s_start, beta_t=self.cfg.beta
                )

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                self._clip_and_step()

                # NOTE: do NOT rebuild s_prefix here. It will be advanced next time the window slides.

                # logging
                agg["nll"] += stats["nll"]; agg["kl"] += stats["kl"]; agg["elbo"] += stats["elbo"]
                count_updates += 1
                if count_updates % max(1, self.cfg.log_every) == 0:
                    print(f"[Exact S={S}] upds={count_updates}  "
                        f"nll={agg['nll']/count_updates:.3f}  "
                        f"kl={agg['kl']/count_updates:.3f}  "
                        f"elbo={agg['elbo']/count_updates:.3f}")

            if steps is not None and step > steps:
                break

        return {k: v / max(1, count_updates) for k, v in agg.items()}



    # ---------- Algorithm 2: Chunk TBPTT (length C) ----------

    def train_chunk(
        self,
        loader: Iterable[Tuple[torch.Tensor, torch.Tensor, Any]],
        steps: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Process in chunks of length C. Within a chunk, build a single graph over the chunk
        by re-encoding live; backprop once; after the step, detach the final state to form
        the prefix for the next chunk.
        """
        self.model.train(); self.enc.train(); self.summ.train()

        C = int(self.cfg.chunk_len)
        assert C >= 1

        s_prev: Optional[torch.Tensor] = None
        chunk_xy: List[Tuple[torch.Tensor, torch.Tensor]] = []
        agg = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        count_updates = 0
        step = 0

        for epoch in range(self.cfg.epochs):
            for D in loader:
                step += 1
                if steps is not None and step > steps:
                    break

                # collect raw pairs
                _, pair = self._advance_detached_raw(s_prev, D)  # returns new detached passing, but we don't use it here
                x_t, y_t = pair
                chunk_xy.append((x_t, y_t))

                if len(chunk_xy) == C or (steps is not None and step == steps):
                    # build from s_start (detached)
                    if s_prev is None:
                        s_start = self.summ.init_state(batch_size=chunk_xy[0][0].shape[0], device=self.device)
                    else:
                        s_start = s_prev.detach()

                    loss, stats = self._compute_window_objective(chunk_xy, s_start, beta_t=self.cfg.beta)
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    self._clip_and_step()

                    # update s_prev by rolling forward with no grad (current weights)
                    with torch.no_grad():
                        s_prev = s_start
                        for (x_c, y_c) in chunk_xy:
                            e_c = self.enc(x_c, y_c)
                            s_prev = self.summ(s_prev, e_c).detach()

                    # clear chunk
                    chunk_xy.clear()

                    # logging
                    agg["nll"] += stats["nll"]; agg["kl"] += stats["kl"]; agg["elbo"] += stats["elbo"]
                    count_updates += 1
                    if count_updates % max(1, self.cfg.log_every) == 0:
                        print(f"[Chunk] upds={count_updates}  nll={agg['nll']/count_updates:.3f}  "
                              f"kl={agg['kl']/count_updates:.3f}  elbo={agg['elbo']/count_updates:.3f}")

            if steps is not None and step > steps:
                break

        return {k: v / max(1, count_updates) for k, v in agg.items()}

    # ---------- Algorithm 3: Approx (micro-steps every S) + Corrective window TBPTT ----------

    def train_approx_stride(
        self,
        loader: Iterable[Tuple[torch.Tensor, torch.Tensor, Any]],
        steps: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Maintain a rolling buffer of length W with RAW (x,y).
        - Micro-step every S: do a single-step ELBO using current weights (re-encode live).
        - Window-end (buffer==W or stream end): do a full-window corrective pass, step, and
          rebuild detached ring so prefix aligns with current weights.
        """
        self.model.train(); self.enc.train(); self.summ.train()

        W = int(self.cfg.window)
        S = int(self.cfg.stride)
        assert W >= 1 and S >= 1

        buffer_xy: List[Tuple[torch.Tensor, torch.Tensor]] = []
        s_det_ring: List[torch.Tensor] = []
        s_det: Optional[torch.Tensor] = None

        agg = {"nll": 0.0, "kl": 0.0, "elbo": 0.0}
        count_updates = 0
        step = 0

        for epoch in range(self.cfg.epochs):
            for D in loader:
                step += 1
                if steps is not None and step > steps:
                    break

                # append raw pair and advance detached running state
                s_det, pair = self._advance_detached_raw(s_det, D)
                buffer_xy.append(pair)
                if len(buffer_xy) > W:
                    buffer_xy.pop(0)
                s_det_ring = self._rebuild_detached_ring(buffer_xy)

                # Micro-step every S (single-step ELBO around the latest element)
                if (len(buffer_xy) >= 1) and (step % S == 0):
                    x_t, y_t = buffer_xy[-1]
                    # pick detached prefix: previous state or init
                    if len(s_det_ring) >= 2:
                        s_prev = s_det_ring[-2].detach()
                    else:
                        s_prev = self.summ.init_state(batch_size=x_t.shape[0], device=self.device)

                    # live re-encode and step once
                    e_t = self.enc(x_t, y_t)
                    s_curr = self.summ(s_prev, e_t)
                    elbo_t, stats_t = self.model.elbo_step(
                        s_prev=s_prev,
                        s_curr=s_curr,
                        x_t=x_t,
                        y_t=y_t,
                        beta=self.cfg.beta,
                        structured=self.cfg.structured_kl,
                    )
                    loss_t = -elbo_t
                    self.opt.zero_grad(set_to_none=True)
                    loss_t.backward()
                    self._clip_and_step()
                    # (optional) you could refresh only the tail; we refresh at window-end below.

                # Window-end corrective TBPTT
                if (len(buffer_xy) == W) or (steps is not None and step == steps):
                    s_start = s_det_ring[0] if len(s_det_ring) > 0 else None
                    loss, stats = self._compute_window_objective(buffer_xy, s_start, beta_t=self.cfg.beta)
                    self.opt.zero_grad(set_to_none=True)
                    loss.backward()
                    self._clip_and_step()

                    # refresh detached ring using current weights
                    s_det_ring = self._rebuild_detached_ring(buffer_xy)

                    # logging
                    agg["nll"] += stats["nll"]; agg["kl"] += stats["kl"]; agg["elbo"] += stats["elbo"]
                    count_updates += 1
                    if count_updates % max(1, self.cfg.log_every) == 0:
                        print(f"[Approx] upds={count_updates}  nll={agg['nll']/count_updates:.3f}  "
                              f"kl={agg['kl']/count_updates:.3f}  elbo={agg['elbo']/count_updates:.3f}")

            if steps is not None and step > steps:
                break

        return {k: v / max(1, count_updates) for k, v in agg.items()}

    # ---------- convenience ----------

    def run_epoch(
        self,
        algo: str,
        loader: Iterable[Tuple[torch.Tensor, torch.Tensor, Any]],
        steps: Optional[int] = None,
    ) -> Dict[str, float]:
        algo = algo.lower()
        if algo == "exact":
            return self.train_exact_window(loader, steps=steps)
        elif algo == "chunk":
            return self.train_chunk(loader, steps=steps)
        elif algo == "approx":
            return self.train_approx_stride(loader, steps=steps)
        else:
            raise ValueError(f"Unknown algo: {algo}. Choose from: exact, chunk, approx.")
