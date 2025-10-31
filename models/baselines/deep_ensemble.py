import copy
import torch
import torch.nn as nn


class DeepEnsemble(nn.Module):
    def __init__(self, base_ctor, M=4):
        super().__init__()
        self.members = nn.ModuleList([base_ctor() for _ in range(M)])
    def forward(self, x):
        return torch.stack([m(x) for m in self.members], dim=0)