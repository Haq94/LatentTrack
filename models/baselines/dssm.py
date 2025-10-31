# DSSM skeleton: transition p(z_t|z_{t-1}), emission p(y_t|z_t)
import torch
import torch.nn as nn


class DSSM(nn.Module):
    def __init__(self, x_dim, y_dim, z_dim=8, K=4):
        super().__init__()
        # TODO: implement deterministic recurrence + stochastic latent
    def forward(self, batch):
        raise NotImplementedError