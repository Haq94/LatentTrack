# Bayes-by-Backprop stub (Gaussian weight posteriors)
import torch
import torch.nn as nn


class BayesLinear(nn.Module):
    def __init__(self, in_f, out_f):
        super().__init__()
        self.mu_w = nn.Parameter(torch.zeros(out_f, in_f))
        self.rho_w = nn.Parameter(torch.full((out_f, in_f), -3.0))
        self.mu_b = nn.Parameter(torch.zeros(out_f))
        self.rho_b = nn.Parameter(torch.full((out_f,), -3.0))
    def forward(self, x):
        eps_w = torch.randn_like(self.mu_w)
        eps_b = torch.randn_like(self.mu_b)
        w = self.mu_w + torch.log1p(torch.exp(self.rho_w))*eps_w
        b = self.mu_b + torch.log1p(torch.exp(self.rho_b))*eps_b
        return x @ w.T + b

class BBBNet(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.l1 = BayesLinear(in_dim, 64)
        self.l2 = BayesLinear(64, out_dim)
    def forward(self, x):
        h = torch.relu(self.l1(x))
        return self.l2(h)