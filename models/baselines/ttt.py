
"""
Test-Time Training (TTT) Wrapper.
Supports a simple supervised inner-loop (needs y and loss_fn) or an unsupervised
entropy-minimization on logits for classification.
"""
from typing import Optional, Callable

import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F


class TTTWrapper(nn.Module):
    def __init__(self, base: nn.Module, inner_steps: int = 1, lr: float = 1e-3, weight_decay: float = 0.0):
        super().__init__()
        self.base = base
        self.inner_steps = inner_steps
        self.lr = lr
        self.weight_decay = weight_decay

    @torch.no_grad()
    def predict(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x)

    def adapt_and_predict(
        self,
        x: torch.Tensor,
        y: Optional[torch.Tensor] = None,
        loss_fn: Optional[Callable[[torch.Tensor, torch.Tensor], torch.Tensor]] = None,
        unsupervised: bool = False,
    ) -> torch.Tensor:
        """
        If y is provided and loss_fn specified -> supervised inner loop.
        Else if unsupervised=True -> entropy-minimization on softmax logits.
        """
        opt = optim.SGD(self.base.parameters(), lr=self.lr, weight_decay=self.weight_decay, momentum=0.0)
        for _ in range(self.inner_steps):
            y_hat = self.base(x)
            if (y is not None) and (loss_fn is not None) and (not unsupervised):
                loss = loss_fn(y_hat, y)
            else:
                probs = F.softmax(y_hat, dim=-1)
                ent = -(probs * torch.log(torch.clamp(probs, 1e-8))).sum(-1).mean()
                loss = ent
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()

        with torch.no_grad():
            return self.base(x)
