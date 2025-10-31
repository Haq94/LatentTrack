import torch
import torch.nn as nn


class MCDropoutNet(nn.Module):
    def __init__(self, base: nn.Module, p=0.1):
        super().__init__()
        self.base = base
        self.p = p
        def enable_dropout(m):
            if isinstance(m, nn.Dropout):
                m.p = p
        self.base.apply(enable_dropout)
    def sample_predict(self, x, K=4):
        self.base.train() # keep dropout on
        preds = [self.base(x) for _ in range(K)]
        return torch.stack(preds, dim=0)