# Test-Time Training wrapper; performs 1–2 inner updates per sample
import torch
import torch.nn as nn
import torch.optim as optim


class TTTWrapper(nn.Module):
    def __init__(self, base: nn.Module, inner_steps=1, lr=1e-3):
        super().__init__()
        self.base = base
        self.inner_steps = inner_steps
        self.lr = lr
    @torch.no_grad()
    def predict(self, x):
        return self.base(x)
    def adapt_and_predict(self, x, y, loss_fn):
        opt = optim.SGD(self.base.parameters(), lr=self.lr)
        for _ in range(self.inner_steps):
            opt.zero_grad()
            y_hat = self.base(x)
            loss = loss_fn(y_hat, y)
            loss.backward()
            opt.step()
        with torch.no_grad():
            return self.base(x)