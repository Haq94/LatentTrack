import torch
import torch.nn.functional as F


def rmse(y, yhat):
    return torch.sqrt(F.mse_loss(yhat, y)).item()


def nll_gaussian_from_params(y, mu, log_sigma):
    var = torch.exp(2*log_sigma)
    return 0.5*(torch.log(2*torch.pi*var) + (y - mu)**2/var).mean().item()


# Stubs for CRPS, ECE, MSE–var R^2, AURC
def crps_stub(*args, **kwargs): return float('nan')
def ece_stub(*args, **kwargs): return float('nan')
def mse_var_r2_stub(*args, **kwargs): return float('nan')
def aurc_stub(*args, **kwargs): return float('nan')