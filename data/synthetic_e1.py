import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import IterableDataset, DataLoader
from itertools import islice


class SyntheticE1(IterableDataset):
    """
    Implements E1 (eqs. 8–17 with b(t), h(t)).

    NEW: yields (X_t, Y_t, t) where (X_t, Y_t) contains N_t iid pairs at the same time t:
      X_t: (N_t, x_dim=1)
      Y_t: (N_t, y_dim=1)
      t  : (1,) long
    """
    def __init__(self, T=12000, sigma0=0.05, sigma1=0.15, a=2.0, sigma2=0.08, seed=0, N_t: int = 1):
        self.T, self.sigma0, self.sigma1, self.a, self.sigma2 = T, sigma0, sigma1, a, sigma2
        self.N_t = int(N_t)
        if self.N_t <= 0:
            raise ValueError(f"N_t must be positive. Got {self.N_t}")
        self.rng = torch.Generator().manual_seed(seed)

    def _regime(self, t):
        if 1 <= t <= 3000: return 'A'
        if 3001 <= t <= 6000: return 'B'
        if 6001 <= t <= 9000: return 'C'
        return "A'"

    def _alpha(self, t):
        if 1 <= t <= 2500: return 0.0
        if 2501 <= t <= 3000: return (t - 2500) / 500.0
        if 3001 <= t <= 5500: return 0.0
        if 5501 <= t <= 6000: return (t - 5500) / 500.0
        if 6001 <= t <= 9000: return 0.3
        return 1.0

    def _fA(self, x): return torch.sin(1.2 * math.pi * x + 0.2 * math.pi)
    def _gA(self, x): return 1.3 * torch.sin(1.2 * math.pi * x + 0.2 * math.pi)
    def _fB(self, x): return 0.5 * x**3 - 0.8 * x + 0.3
    def _gB(self, x): return 0.5 * x**3 - 0.8 * x - 0.1

    def _fC(self, x, t):
        f_t = 0.6 + 0.3 / 3000.0 * (t - 6000)
        phi_t = 0.2 * math.pi + math.pi / 3000.0 * (t - 6000)
        return torch.sin(2 * math.pi * f_t * x + phi_t)

    def _gC(self, x, t):
        f_t = 0.6 + 0.3 / 3000.0 * (t - 6000)
        phi_t = 0.2 * math.pi + math.pi / 3000.0 * (t - 6000)
        return 1.1 * torch.sin(2 * math.pi * f_t * x + phi_t)

    def _b(self, t, beta=0.05, P_b=1500):
        return beta * math.sin(2 * math.pi * t / P_b)

    def _h(self, t, P_sigma=2000):
        # triangle wave in [0,1]
        u = ((t - 1) % P_sigma) / P_sigma
        return 1.0 - abs(2 * u - 1.0)

    def __iter__(self):
        for t in range(1, self.T + 1):
            # Sample a *set* of x values at this time t
            # X: (N_t, 1)
            X = torch.empty(self.N_t, 1, dtype=torch.float32).uniform_(-2.0, 2.0, generator=self.rng)

            reg = self._regime(t)
            alpha = self._alpha(t)

            if reg == 'A':
                mu = (1 - alpha) * self._fA(X) + alpha * self._gA(X)
            elif reg == 'B':
                mu = (1 - alpha) * self._fB(X) + alpha * self._gB(X)
            elif reg == 'C':
                mu = (1 - alpha) * self._fC(X, t) + alpha * self._gC(X, t)
            else:  # A'
                mu = self._gA(X)

            mu = mu + self._b(t)

            sigma = (
                self.sigma0
                + self.sigma1 * torch.sigmoid(self.a * X)
                + self.sigma2 * self._h(t)
            )

            eps = torch.randn(self.N_t, 1, dtype=torch.float32, generator=self.rng)
            Y = mu + sigma * eps  # (N_t, 1)

            yield X, Y, torch.tensor([t], dtype=torch.long)


# ---------- Simple Gaussian regressor (mu, log_sigma) ----------
class GaussianRegressor(nn.Module):
    def __init__(self, in_dim=1, hidden=64, out_dim=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 2 * out_dim)  # outputs [mu, log_sigma]
        )
        self.out_dim = out_dim

    def forward(self, x):
        h = self.net(x)                  # (B, 2*out_dim)
        mu, log_sigma = torch.chunk(h, 2, dim=-1)
        return mu, log_sigma.clamp(-5, 2)


def nll_gaussian(y, mu, log_sigma):
    var = torch.exp(2 * log_sigma)
    return 0.5 * (torch.log(2 * torch.pi * var) + (y - mu) ** 2 / var).mean()


def rmse(y, yhat):
    return torch.sqrt(F.mse_loss(yhat, y)).item()


if __name__ == "__main__":
    # --------- Config ---------
    T = 12000
    N_t = 8          # number of (x,y) pairs per time step
    batch_size = 64  # batching over time-steps (each item contains N_t points)
    epochs = 2
    lr = 1e-3
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)

    # --------- Data ---------
    ds = SyntheticE1(T=T, seed=0, N_t=N_t)
    loader = DataLoader(ds, batch_size=batch_size, num_workers=0)

    # --------- Model/opt ---------
    model = GaussianRegressor(in_dim=1, hidden=64, out_dim=1).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    # --------- Train (static baseline demo: treat each time step as batch of size N_t) ---------
    for epoch in range(1, epochs + 1):
        model.train()
        running_nll, running_rmse, n_batches = 0.0, 0.0, 0

        for X, Y, t in loader:
            # X: (B, N_t, 1), Y: (B, N_t, 1)
            X, Y = X.to(device), Y.to(device)

            # Flatten points: (B*N_t, 1)
            Xf = X.view(-1, X.shape[-1])
            Yf = Y.view(-1, Y.shape[-1])

            mu, log_sigma = model(Xf)
            loss = nll_gaussian(Yf, mu, log_sigma)

            opt.zero_grad()
            loss.backward()
            opt.step()

            with torch.no_grad():
                running_nll += loss.item()
                running_rmse += rmse(Yf, mu)
                n_batches += 1

        print(f"[Epoch {epoch}] NLL: {running_nll / n_batches:.4f} | RMSE: {running_rmse / n_batches:.4f}")

        if epoch < epochs:
            loader = DataLoader(SyntheticE1(T=T, seed=epoch, N_t=N_t), batch_size=batch_size, num_workers=0)

    # --------- Quick evaluation on a fresh stream ---------
    model.eval()
    test_loader = DataLoader(SyntheticE1(T=4000, seed=123, N_t=N_t), batch_size=batch_size, num_workers=0)
    test_nll, test_rmse, n_batches = 0.0, 0.0, 0
    with torch.no_grad():
        for X, Y, t in test_loader:
            X, Y = X.to(device), Y.to(device)
            Xf = X.view(-1, X.shape[-1])
            Yf = Y.view(-1, Y.shape[-1])
            mu, log_sigma = model(Xf)
            test_nll += nll_gaussian(Yf, mu, log_sigma).item()
            test_rmse += rmse(Yf, mu)
            n_batches += 1

    print(f"[Test] NLL: {test_nll / n_batches:.4f} | RMSE: {test_rmse / n_batches:.4f}")


