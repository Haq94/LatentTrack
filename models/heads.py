import torch
import torch.nn as nn

class GaussianHead(nn.Module):
    """Simple Gaussian head producing (mu, log_sigma)."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.mu = nn.Linear(in_dim, out_dim)
        self.log_sigma = nn.Linear(in_dim, out_dim)

    def forward(self, h):
        mu = self.mu(h)
        log_sigma = self.log_sigma(h).clamp(-5, 2)
        return mu, log_sigma

def nll_gaussian(y, mu, log_sigma):
    """Negative log-likelihood for diagonal Gaussian."""
    var = torch.exp(2 * log_sigma)
    return 0.5 * (torch.log(2 * torch.pi * var) + (y - mu) ** 2 / var).mean()
