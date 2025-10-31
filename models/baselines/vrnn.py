# Minimal VRNN stub for training/eval hooks; fill with standard VRNN components
import torch
import torch.nn as nn

class VRNN(nn.Module):
    def __init__(self, x_dim, y_dim, h_dim=128, z_dim=8, K=4):
        super().__init__()
        # TODO: implement prior, posterior, decoder per VRNN
    def forward(self, batch):
        raise NotImplementedError