# training\train_latenttrack.py

"""
A simple train script for LatentTrack supporting three online algorithms and both ELBO variants.
This uses the SyntheticE1 stream by default and mirrors the paper's Section 2.5 algorithms.
"""
import argparse
from pathlib import Path
import time

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

# Local imports 

from models.latenttrack import LatentTrack
from models.backbones.gru_summarizer import GRUSummarizer, Enc
from data.synthetic_e1 import SyntheticE1
from training.algorithms import LatentTrackTrainer, TrainerCfg
from utils.timing import wrap_trainer_for_timing
from utils.config_loader import parse_args_with_config

def make_predictor_template(x_dim: int, y_dim: int, hidden_dim: int = 64):
    return nn.Sequential(
        nn.Linear(x_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, hidden_dim), nn.ReLU(),
        nn.Linear(hidden_dim, 2 * y_dim),
    )

def epoch_seed(base_seed: int, ep: int) -> int:
    """
    Simple helper: return the RNG seed for epoch `ep`,
    so epoch 1 uses base_seed, epoch 2 uses base_seed + 1, etc.
    """
    return int(base_seed + (ep - 1))


def main():
    p = argparse.ArgumentParser(description="Train LatentTrack with online algorithms (Exact, Chunk, Approx).")
    p.add_argument("--algo", type=str, default="exact", choices=["exact", "chunk", "approx"],
                   help="Training algorithm: exact (Alg.1), chunk (Alg.3), approx (Alg.4).")
    p.add_argument("--structured", action="store_true", help="Use Structured ELBO (expected transition KL).")
    p.add_argument("--kl_mc", type=int, default=3, help="Number of samples used in structured ELBO.")
    p.add_argument("--W", type=int, default=256, help="Window length.")
    p.add_argument("--S", type=int, default=1, help="Stride for updates/micro-steps.")
    p.add_argument("--weighting", type=str, default="fixed_recency", choices=["fixed_recency", "surprise"])
    p.add_argument("--recency_lambda", type=float, default=1.0, help="Lambda for fixed recency weights.")
    p.add_argument("--surprise_alpha", type=float, default=1.0, help="Alpha for surprise-aware weights.")
    p.add_argument("--ema_alpha", type=float, default=0.05, help="EMA smoothing for surprise-aware weights.")
    p.add_argument("--beta", type=float, default=1.0, help="KL weight beta.")
    p.add_argument("--K", type=int, default=4, help="Mixture samples (also set in model init).")
    p.add_argument("--grad_clip", type=float, default=1.0, help="Gradient clipping norm.")
    p.add_argument("--epochs", type=int, default=1, help="Number of epochs over the stream (restarts the stream).")
    p.add_argument("--T", type=int, default=12000, help="Stream length (E1).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    # Use the equalized synthetic config by default when running with F5
    args = parse_args_with_config(
        p,
        default_config="configs/e1_synthetic_config.json",
    )

    args.epochs = 2
    args.algo = "approx"
    args.W = 4
    args.S = 2
    args.structured = False
    args.kl_mc = 3
    args.weighting = "surprise"
    args.recency_lambda = 0.5
    args.surprise_alpha = 0.7
    args.ema_alpha = 0.05

    torch.manual_seed(args.seed)

    # Data (batch_size=1 to keep causal state semantics clean)
    ds = SyntheticE1(T=args.T, seed=args.seed)
    loader = DataLoader(ds, batch_size=1, num_workers=0)

    # Encoder + Summarizer + Latent + Predictor
    x_dim, y_dim, s_dim, z_dim, enc_dim, hidden_dim = 1, 1, 64, 8, 32, 64
    enc = Enc(x_dim=x_dim, y_dim=y_dim, enc_dim=enc_dim).to(args.device)
    summ = GRUSummarizer(in_dim=enc_dim, hidden_dim=s_dim).to(args.device)

    # LatentTrack (LT-full using a small MLP template)
    predictor_template = make_predictor_template(x_dim=x_dim, y_dim=y_dim, hidden_dim=hidden_dim)
    lt = LatentTrack(
        s_dim=s_dim, x_dim=x_dim, y_dim=y_dim,
        z_dim=z_dim, K=args.K,
        predictor=predictor_template,
        structured=args.structured,
        kl_mc=args.kl_mc
    ).to(args.device)

    opt = torch.optim.Adam(
        list(enc.parameters()) + list(summ.parameters()) + list(lt.parameters()),
        lr=args.lr
    )

    cfg = TrainerCfg(
        epochs=args.epochs,
        W=args.W, S=args.S,
        weighting=args.weighting,
        recency_lambda=args.recency_lambda,
        surprise_alpha=args.surprise_alpha,
        ema_alpha=args.ema_alpha,
        structured_kl=args.structured,
        kl_mc = args.kl_mc,
        beta=args.beta,
        K=args.K,
        grad_clip=args.grad_clip
    )

    trainer = LatentTrackTrainer(lt, enc, summ, opt, cfg, args.device)

    wrap_trainer_for_timing(trainer, steps_default=args.T)

    # Choose algorithm
    algo = args.algo
    total_logs = None
    for ep in range(1, args.epochs + 1):
        # Get seed for reproducibility
        seed_ep = epoch_seed(args.seed, ep)
        # Recreate an iterator each epoch
        stream_iter = iter(DataLoader(SyntheticE1(T=args.T, seed=seed_ep), batch_size=1, num_workers=0))
        if algo == "exact":
            logs = trainer.train_exact_window(stream_iter, steps=args.T)
        elif algo == "chunk":
            logs = trainer.train_chunk_stride(stream_iter, steps=args.T)
        elif algo == "approx":
            logs = trainer.train_approx_stride(stream_iter, steps=args.T)
        else:
            raise ValueError(f"Unknown algo {algo}")

        print(f"[epoch {ep}] ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | KL {logs['kl']:.4f} | sec {logs['train_sec']:.1f}")
        total_logs = logs if total_logs is None else total_logs

    # Quick predictive sanity on a fresh stream
    lt.eval(); enc.eval(); summ.eval()
    test_loader = DataLoader(SyntheticE1(T=1000, seed=123), batch_size=1, num_workers=0)
    s_prev = None
    mse_sum = 0.0; n = 0
    with torch.no_grad():
        for x, y, t in test_loader:
            x, y = x.to(args.device), y.to(args.device)
            if s_prev is None:
                s_prev = summ.init_state(1, device=args.device)
            mean, var = lt.predict_mixture(s_prev, x)
            mse_sum += F.mse_loss(mean, y).item()
            s_prev = summ(s_prev, enc(x, y))
            n += 1
    print(f"[test] MSE: {mse_sum / max(1,n):.4f}")

if __name__ == "__main__":
    main()
