
from typing import Tuple

import torch
import torch.nn as nn


class MCDropoutNet(nn.Module):
    """
    Wrapper that forces dropout to stay active at test time and provides MC sampling.
    The base network should contain nn.Dropout layers.
    """
    def __init__(self, base: nn.Module, p: float = 0.1):
        super().__init__()
        self.base = base
        self.p = p
        self._set_dropout_p(self.base, p)

    @staticmethod
    def _set_dropout_p(module: nn.Module, p: float):
        for m in module.modules():
            if isinstance(m, nn.Dropout):
                m.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)

    @torch.no_grad()
    def sample_predict(self, x: torch.Tensor, K: int = 10) -> torch.Tensor:
        self.base.train()  # keep dropout active
        preds = [self.base(x) for _ in range(K)]
        return torch.stack(preds, dim=0)  # (K, B, D)

    @torch.no_grad()
    def predict(self, x: torch.Tensor, K: int = 30) -> Tuple[torch.Tensor, torch.Tensor]:
        y = self.sample_predict(x, K=K)
        return y.mean(0), y.var(0, unbiased=False)
