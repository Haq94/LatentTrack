import torch
import torch.nn as nn


class HyperNet(nn.Module):
    """Maps z_t to predictor weights θ_t. For LT-head, emits only final layer."""
    def __init__(self, z_dim, out_params, hidden_dim=64):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(z_dim, hidden_dim), nn.ReLU(), nn.Linear(hidden_dim, out_params))
    def forward(self, z):
        return self.net(z)