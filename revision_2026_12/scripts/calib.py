"""Calibration metrics of a one-step predictive that is a K-component Gaussian mixture (the paper's eval returns
series__mu_samps and series__var_samps, shape (T, K, N_t, D_y); equal weights 1/K).

Per test step and output dim:
  PIT  = (1/K) sum_k Phi((y - mu_k) / s_k)                        (exact for the mixture)
  CRPS = closed form for a Gaussian mixture (Grimit et al. 2006):
         sum_k w_k A(y - mu_k, s_k^2) - 1/2 sum_{k,l} w_k w_l A(mu_k - mu_l, s_k^2 + s_l^2),
         A(m, v) = 2 sqrt(v) phi(m / sqrt(v)) + m (2 Phi(m / sqrt(v)) - 1)
Reported over the test stream:
  cov{50,80,90,95}  fraction of steps whose central interval at that level contains y (from the PIT)
  calib_err         mean over p = 0.05, 0.10, ..., 0.95 of |fraction(PIT <= p) - p|
  crps_mean, crps_trim (upper-1% trimmed, as for NLL), crps_med
  width90_mean      mean width of the central 90% interval of the moment-matched Gaussian (sharpness)
"""
import numpy as np
from scipy.special import ndtr

LEVELS = (0.5, 0.8, 0.9, 0.95)
P_GRID = np.round(np.arange(0.05, 0.951, 0.05), 2)


def _A(m, v):
    s = np.sqrt(np.maximum(v, 1e-12)); z = m / s
    return 2 * s * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi) + m * (2 * ndtr(z) - 1)


def _trim(a, p=1.0):
    q = np.quantile(a, 1 - p / 100, method="higher"); return float(a[a <= q].mean())


def calib_metrics(res, chunk=400):
    mu = np.asarray(res["series__mu_samps"], dtype=np.float64)    # (T, K, N_t, D)
    var = np.asarray(res["series__var_samps"], dtype=np.float64)
    y = np.asarray(res["series__y"], dtype=np.float64)            # (T, N_t, D)
    T, K = mu.shape[:2]
    mu = mu.reshape(T, K, -1); var = var.reshape(T, K, -1); y = y.reshape(T, -1)
    pit = np.empty_like(y); crps = np.empty_like(y)
    for a in range(0, T, chunk):
        b = min(T, a + chunk); m, v, yy = mu[a:b], var[a:b], y[a:b]
        pit[a:b] = ndtr((yy[:, None] - m) / np.sqrt(np.maximum(v, 1e-12))).mean(1)
        t1 = _A(yy[:, None] - m, v).mean(1)
        t2 = _A(m[:, :, None] - m[:, None, :], v[:, :, None] + v[:, None, :]).mean((1, 2))
        crps[a:b] = t1 - 0.5 * t2
    pit_f = pit.ravel(); c = crps.mean(1)
    out = {f"cov{int(l * 100)}": float(np.mean((pit_f >= (1 - l) / 2) & (pit_f <= (1 + l) / 2))) for l in LEVELS}
    out["calib_err"] = float(np.mean([abs(np.mean(pit_f <= p) - p) for p in P_GRID]))
    out.update(crps_mean=float(c.mean()), crps_trim=_trim(c), crps_med=float(np.median(c)))
    vt = np.asarray(res["series__var_tot"], dtype=np.float64).reshape(T, -1)
    out["width90_mean"] = float((2 * 1.6448536269514722 * np.sqrt(vt)).mean())
    return out
