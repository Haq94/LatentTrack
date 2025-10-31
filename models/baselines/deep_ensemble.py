
from typing import Callable, Tuple

import torch
import torch.nn as nn


class DeepEnsemble(nn.Module):
    """
    Standard Deep Ensemble of M independently initialized networks.
    Exposes:
      - forward(x) -> (M, B, D)
      - predict(x) -> mean, var across ensemble
    """
    def __init__(self, base_ctor: Callable[[], nn.Module], M: int = 5):
        super().__init__()
        self.members = nn.ModuleList([base_ctor() for _ in range(M)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        preds = [m(x) for m in self.members]
        return torch.stack(preds, dim=0)  # (M, B, D)

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        y = self.forward(x)  # (M, B, D)
        mean = y.mean(dim=0)
        var = y.var(dim=0, unbiased=False)
        return mean, var
