# utils/beta_schedule.py

import math
from dataclasses import dataclass

@dataclass
class BetaSchedule:
    """
    KL beta schedule driven by optimizer update steps.

    Usage:
        sched = BetaSchedule(kind="linear", beta_max=1.0, warmup_updates=200)
        beta_u = sched(update_step)
    """
    kind: str = "constant"     # ["constant","linear","cosine","sigmoid"]
    beta_max: float = 1.0
    warmup_updates: int = 0    # number of optimizer steps to reach beta_max
    beta_min: float = 0.0      # usually 0
    sigmoid_k: float = 10.0    # steepness for sigmoid

    def __call__(self, update_step: int) -> float:
        u = int(update_step)
        if self.kind == "constant" or self.warmup_updates <= 0:
            return float(self.beta_max)

        # progress in [0,1]
        p = min(max(u / float(self.warmup_updates), 0.0), 1.0)

        if self.kind == "linear":
            beta = self.beta_min + (self.beta_max - self.beta_min) * p

        elif self.kind == "cosine":
            # slow start, smooth finish
            beta = self.beta_min + (self.beta_max - self.beta_min) * 0.5 * (1.0 - math.cos(math.pi * p))

        elif self.kind == "sigmoid":
            # centered sigmoid in [0,1]
            # map p∈[0,1] -> s∈[-1,1]
            s = 2.0 * p - 1.0
            # sigmoid squashed to [0,1]
            q = 1.0 / (1.0 + math.exp(-self.sigmoid_k * s))
            beta = self.beta_min + (self.beta_max - self.beta_min) * q

        else:
            raise ValueError(f"Unknown beta schedule kind='{self.kind}'")

        return float(beta)