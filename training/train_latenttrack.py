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
from models.predictor_template import predictor_template
from data.synthetic_e1 import SyntheticE1
from training.algorithms import LatentTrackTrainer, TrainerCfg
from utils.timing import wrap_trainer_for_timing
from utils.config_loader import parse_args_with_config
from utils.checkpoint import save_lt_bundle


def _default_run_dir(args) -> Path:
    stamp = time.strftime("%Y%m%d_%H%M%S")
    parts = [
        "latenttrack",
        str(getattr(args, "algo", "algo")),
        f"seed{getattr(args, 'seed', 0)}",
        f"T{getattr(args, 'T', 'na')}",
        f"W{getattr(args, 'W', 'na')}",
        f"S{getattr(args, 'S', 'na')}",
        "structured" if getattr(args, "structured", False) else "unstructured",
    ]
    run_name = getattr(args, "run_name", "")
    if run_name:
        parts.append(run_name)
    parts.append(stamp)
    return Path("runs") / "latenttrack" / "_".join(parts)


def _ckpt_path(args, run_dir: Path, tag: str) -> Path:
    return run_dir / f"latenttrack_{getattr(args, 'algo', 'algo')}_{tag}.pt"

def epoch_seed(base_seed: int, ep: int) -> int:
    """
    Simple helper: return the RNG seed for epoch `ep`,
    so epoch 1 uses base_seed, epoch 2 uses base_seed + 1, etc.
    """
    return int(base_seed + (ep - 1))

@torch.no_grad()
def eval_latenttrack(lt, enc, summ, device, args):
    """
    Mirrors eval_regression* in train_baselines.py but for LT stack.
    Evaluates on a fresh SyntheticE1 stream using causal summary updates.
    """
    lt.eval()
    enc.eval()
    summ.eval()

    ds = SyntheticE1(T=args.eval_T, seed=args.eval_seed)
    loader = DataLoader(ds, batch_size=1, num_workers=0)

    # init summary state once
    s_prev = summ.init_state(batch_size=1, device=device)

    mse = 0.0
    n = 0
    for x, y, t in loader:
        x, y = x.to(device), y.to(device)

        mean, _var = lt.predict_mixture(s_prev, x, K=args.eval_K)
        mse += F.mse_loss(mean, y).item()

        e_t = enc(x, y)
        s_prev = summ(s_prev, e_t).detach()
        n += 1

    mse = mse / max(1, n)
    print(f"[test][LT] MSE {mse:.4f}")
    return mse


def train_latenttrack(args):
    """
    Mirrors train_* functions in train_baselines.py:
      - build model + optimizer
      - train
      - optional checkpoint
      - eval
    """
    device = args.device
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    # --- dims (keep your current defaults, allow overrides if present) ---
    x_dim, y_dim = args.x_dim, 1
    s_dim = getattr(args, "lt_state_dim", 64)
    z_dim = getattr(args, "lt_z_dim", getattr(args, "z_dim", 8))
    enc_dim = getattr(args, "enc_dim", 32)
    hidden_dim = getattr(args, "lt_hidden_dim", 64)

    enc = Enc(x_dim=x_dim, y_dim=y_dim, enc_dim=enc_dim).to(device)
    summ = GRUSummarizer(in_dim=enc_dim, hidden_dim=s_dim).to(device)

    predictor = predictor_template(x_dim=x_dim, y_dim=y_dim, hidden_dim=hidden_dim)
    lt = LatentTrack(
        h_dim=s_dim, x_dim=x_dim, y_dim=y_dim,
        z_dim=z_dim, K=args.K,
        predictor=predictor,
        structured=args.structured,
        kl_mc=args.kl_mc,
    ).to(device)

    opt = torch.optim.Adam(
        list(enc.parameters()) + list(summ.parameters()) + list(lt.parameters()),
        lr=args.lr,
    )

    cfg = TrainerCfg(
        epochs=args.epochs,
        W=args.W,
        S=args.S,
        weighting=args.weighting,
        recency_lambda=args.recency_lambda,
        surprise_alpha=args.surprise_alpha,
        ema_alpha=args.ema_alpha,
        structured_kl=args.structured,
        kl_mc=args.kl_mc,
        beta=args.beta,
        K=args.K,
        grad_clip=args.grad_clip,
    )

    trainer = LatentTrackTrainer(lt, enc, summ, opt, cfg, device)
    wrap_trainer_for_timing(trainer, steps_default=args.T)

    total_logs = None

    # --- training ---
    for ep in range(1, args.epochs + 1):
        seed_ep = epoch_seed(args.seed, ep)
        stream_iter = iter(DataLoader(SyntheticE1(T=args.T, seed=seed_ep), batch_size=1, num_workers=0))

        if args.algo == "exact":
            logs = trainer.train_exact_window(stream_iter, steps=args.T)
        elif args.algo == "chunk":
            logs = trainer.train_chunk_stride(stream_iter, steps=args.T)
        elif args.algo == "approx":
            logs = trainer.train_approx_stride(stream_iter, steps=args.T)
        else:
            raise ValueError(f"Unknown algo: {args.algo}")

        print(
            f"[LT][ep {ep}] ELBO {logs['elbo']:.4f} | NLL {logs['nll']:.4f} | "
            f"KL {logs['kl']:.4f} | sec {logs['train_sec']:.1f}"
        )
        total_logs = logs

    # --- checkpoint (mirrors baselines) ---
    if getattr(args, "save", False):
        run_dir = Path(args.save_dir) if getattr(args, "save_dir", "") else _default_run_dir(args)
        run_dir.mkdir(parents=True, exist_ok=True)
        ckpt = _ckpt_path(args, run_dir, tag="final")
        save_lt_bundle(
            ckpt,
            lt=lt,
            enc=enc,
            summ=summ,
            optimizer=opt,
            args=args,
            cfg=cfg,
            metrics=total_logs,
            epoch=args.epochs,
            extra={"algo": args.algo, "structured": args.structured, "kl_mc": args.kl_mc},
        )
        print(f"[LT] Saved checkpoint: {ckpt}")

    # --- eval (mirrors baselines) ---
    return eval_latenttrack(lt, enc, summ, device, args)


if __name__ == "__main__":
    p = argparse.ArgumentParser(
        description="Train/eval LatentTrack (config-first)."
    )

    # Optional lightweight overrides (nice for quick CLI/F5 tweaks)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--T", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)

    # Allow overriding LT algorithm quickly
    p.add_argument("--algo", type=str, default=None, choices=["exact", "chunk", "approx"])

    # Saving overrides
    p.add_argument("--save", action="store_true")
    p.add_argument("--save_dir", type=str, default="")
    p.add_argument("--run_name", type=str, default="")

    # Parse args + merge JSON config
    # NOTE: parse_args_with_config injects --config automatically.
    args = parse_args_with_config(p, default_config="configs/e1_synthetic/LT_exact.json")

    # ---------------- normalize / bridge keys ----------------

    # Device default
    if getattr(args, "device", None) is None:
        args.device = "cuda" if torch.cuda.is_available() else "cpu"

    # Window/stride aliases: LT trainer expects W/S; configs usually provide window/stride
    if getattr(args, "W", None) is None:
        args.W = int(getattr(args, "window"))
    if getattr(args, "S", None) is None:
        args.S = int(getattr(args, "stride"))
    args.window = int(args.W)
    args.stride = int(args.S)

    # Algo: CLI wins; else config's train.algo should have been flattened into args.algo
    if getattr(args, "algo", None) is None:
        args.algo = "exact"

    # Eval defaults
    if getattr(args, "eval_K", None) is None:
        # Prefer K if present; else fall back to lt_K
        if getattr(args, "K", None) is not None:
            args.eval_K = int(args.K)
        elif getattr(args, "lt_K", None) is not None:
            args.eval_K = int(args.lt_K)

    # ---- LatentTrack naming bridges from gen_config ----
    # K: your gen_config uses lt_K for LT mixture components
    if getattr(args, "K", None) is None and getattr(args, "lt_K", None) is not None:
        args.K = int(args.lt_K)

    # structured / kl_mc: your gen_config uses lt_structured / lt_kl_mc
    if getattr(args, "structured", None) is None and getattr(args, "lt_structured", None) is not None:
        args.structured = bool(args.lt_structured)
    if getattr(args, "kl_mc", None) is None and getattr(args, "lt_kl_mc", None) is not None:
        args.kl_mc = int(args.lt_kl_mc)

    # dims: train_latenttrack expects lt_state_dim, lt_z_dim, enc_dim, lt_hidden_dim
    # your gen_config uses lt_hyper_hidden_dim (use that as lt_hidden_dim)
    if getattr(args, "lt_hidden_dim", None) is None and getattr(args, "lt_hyper_hidden_dim", None) is not None:
        args.lt_hidden_dim = int(args.lt_hyper_hidden_dim)

    # Seed
    if getattr(args, "seed", None) is not None:
        torch.manual_seed(int(args.seed))
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(int(args.seed))

    # Quick run summary (super helpful when debugging)
    print(f"[cfg] {getattr(args, 'config', '')}")
    print(
        f"[run] algo={args.algo} seed={args.seed} device={args.device} "
        f"T={args.T} epochs={args.epochs} W={args.W} S={args.S} "
        f"K={args.K} eval_K={args.eval_K} structured={getattr(args,'structured',False)} "
        f"kl_mc={getattr(args,'kl_mc',None)} save={getattr(args,'save',False)}"
    )

    train_latenttrack(args)
