"""Train pure PPO on the analytical MUAV slung-load task matched to the CCM setup."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from muav_dynamics import MuavModelCfg
from muav_env import MuavSlungEnv


def _hidden_dims(values: list[int] | None, default: list[int]) -> list[int]:
    """Return user-provided hidden dims or a safe default."""
    return values if values else default


def agent_cfg(args: argparse.Namespace) -> dict:
    """Return the rsl_rl PPO configuration for the 9-DOF MUAV direct action."""
    return {
        "seed": args.seed,
        "device": "cpu",
        "num_steps_per_env": args.steps,
        "save_interval": 50,
        "obs_groups": {"actor": ["policy"], "critic": ["policy"]},
        "actor": {
            "class_name": "rsl_rl.models.MLPModel",
            "hidden_dims": _hidden_dims(args.actor_hidden_dims, [128, 128]),
            "activation": "elu",
            "obs_normalization": True,
            "distribution_cfg": {
                "class_name": "rsl_rl.modules.GaussianDistribution",
                "init_std": args.init_std,
            },
        },
        "critic": {
            "class_name": "rsl_rl.models.MLPModel",
            "hidden_dims": _hidden_dims(args.critic_hidden_dims, [256, 256]),
            "activation": "elu",
            "obs_normalization": True,
        },
        "algorithm": {
            "class_name": "rsl_rl.algorithms.PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": args.clip_param,
            "entropy_coef": args.entropy_coef,
            "num_learning_epochs": args.num_learning_epochs,
            "num_mini_batches": args.num_mini_batches,
            "learning_rate": args.learning_rate,
            "schedule": "adaptive",
            "gamma": 0.995,
            "lam": 0.95,
            "desired_kl": args.desired_kl,
            "max_grad_norm": 1.0,
            "rnd_cfg": None,
        },
    }


def main() -> None:
    """Build the analytical MUAV batch and run PPO."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=2048)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default_device)
    parser.add_argument(
        "--trajectory",
        choices=("hover", "circular", "circular_yaw_aligned", "circular_gate"),
        default="circular",
    )
    parser.add_argument("--log_dir", default="train_out/muav_slung_pureppo")
    parser.add_argument("--resume", default=None)
    parser.add_argument("--actor_hidden_dims", nargs="*", type=int, default=None)
    parser.add_argument("--critic_hidden_dims", nargs="*", type=int, default=None)
    parser.add_argument("--init_std", type=float, default=0.02)
    parser.add_argument("--learning_rate", type=float, default=5.0e-5)
    parser.add_argument("--clip_param", type=float, default=0.05)
    parser.add_argument("--desired_kl", type=float, default=0.003)
    parser.add_argument("--entropy_coef", type=float, default=0.0)
    parser.add_argument("--num_learning_epochs", type=int, default=3)
    parser.add_argument("--num_mini_batches", type=int, default=8)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = MuavModelCfg(trajectory=args.trajectory)
    env = MuavSlungEnv(args.num_envs, args.device, cfg, seed=args.seed)
    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = agent_cfg(args)
    train_cfg["device"] = args.device
    runner = OnPolicyRunner(
        env, train_cfg, log_dir=str(log_dir), device=args.device
    )
    if args.resume:
        runner.load(args.resume)
    print(
        f"[train muav] envs={args.num_envs} iterations={args.iterations} "
        f"trajectory={cfg.trajectory} device={args.device} log_dir={log_dir}",
        flush=True,
    )
    runner.learn(args.iterations, init_at_random_ep_len=True)
    print(
        f"[train muav] complete: model_{runner.current_learning_iteration}.pt",
        flush=True,
    )


if __name__ == "__main__":
    main()
