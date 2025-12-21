# delete.py
from types import SimpleNamespace
import torch

from training.trainer import Trainer

COMMON = dict(
    experiment="smoke_test",
    T=20,
    T_eval=25,
    seed=0,
    seed_eval=123,
    K_eval=3,
    device="cuda" if torch.cuda.is_available() else "cpu",
    lr=1e-3,
    epochs=1,
    window=4,
    stride=2,
    weighting="suprise",
    recency_lambda=0.75,
    surprise_alpha=0.8,
    ema_alpha=0.9,
    beta=1.0,
    save_path="results",
    K=5,
    N_t=9,
)

def run(model: str, **kw):
    args = SimpleNamespace(model=model, **COMMON, **kw)
    ret = Trainer(args).train()
    print(f"[SMOKE][{model}] train_logs={ret.logs} test={ret.test_metrics} ckpt={ret.ckpt_path}")
    return ret

if __name__ == "__main__":
    # Pick one:
    model = "deep_ensemble"  # "deep_ensemble" | "mc_dropout" | "dssm" | "vrnn" | "lt_unstruct" | "lt_struct"

    if model == "bbb":
        run("bbb", hidden=64)

    elif model == "deep_ensemble":
        run("deep_ensemble", hidden=64, M=3)

    elif model == "mc_dropout":
        run("mc_dropout", hidden=64, dropout_p=0.1)

    elif model == "dssm":
        run("dssm", state_dim=64, z_dim=8, K_elbo=1, K_eval=1)

    elif model == "vrnn":
        run("vrnn", state_dim=64, z_dim=8, K_elbo=1, K_eval=1)

    elif model == "lt_unstruct":
        run(
            "latenttrack",
            algo="exact",
            K=5,
            K_eval=5,
            structured=False,
            kl_mc=1,
            lt_state_dim=64,
            lt_z_dim=8,
            enc_dim=32,
            lt_hidden_dim=64,
        )

    elif model == "lt_struct":
        run(
            "latenttrack",
            algo="exact",
            K=5,
            K_eval=5,
            structured=True,
            kl_mc=1,
            lt_state_dim=64,
            lt_z_dim=8,
            enc_dim=32,
            lt_hidden_dim=64,
        )

    else:
        raise ValueError(f"Unknown model selector: {model}")


