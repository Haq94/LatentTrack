# models\baselines\mlp.py

import torch
import torch.nn as nn

class MLP(nn.Module):
    """Simple 2-layer MLP used by several baselines."""
    def __init__(self, in_dim: int = 1, hidden: int = 128, out_dim: int = 1, dropout_p: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(hidden, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)