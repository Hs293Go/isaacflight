"""Train PPO on the analytical simplified variable-length slung-load system."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from dynamics import ModelCfg
from env import SimplifiedSlungEnv


def agent_cfg(seed: int, steps: int) -> dict:
    """Return the rsl_rl 3.x PPO configuration for the three effective inputs."""
    return {
        "seed": seed,
        "device": "cpu",  # runner receives the selected device explicitly
        "num_steps_per_env": steps,
        "save_interval": 50,
        "obs_groups": {"policy": ["policy"], "critic": ["policy"]},
        "policy": {
            "class_name": "ActorCritic",
            "init_noise_std": 0.8,
            "actor_obs_normalization": True,
            "critic_obs_normalization": True,
            "actor_hidden_dims": [128, 128],
            "critic_hidden_dims": [128, 128],
            "activation": "elu",
        },
        "algorithm": {
            "class_name": "PPO",
            "value_loss_coef": 1.0,
            "use_clipped_value_loss": True,
            "clip_param": 0.2,
            "entropy_coef": 0.002,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "learning_rate": 3.0e-4,
            "schedule": "adaptive",
            "gamma": 0.995,
            "lam": 0.95,
            "desired_kl": 0.01,
            "max_grad_norm": 1.0,
        },
    }


def main() -> None:
    """Build the analytical batch and run PPO."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--log_dir", default="train_out/simplified_slung")
    parser.add_argument("--resume", default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    cfg = ModelCfg()
    env = SimplifiedSlungEnv(args.num_envs, args.device, cfg, seed=args.seed)
    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    train_cfg = agent_cfg(args.seed, args.steps)
    train_cfg["device"] = args.device
    runner = OnPolicyRunner(
        env, train_cfg, log_dir=str(log_dir), device=args.device
    )
    if args.resume:
        runner.load(args.resume)
    print(
        f"[train simplified] envs={args.num_envs} iterations={args.iterations} "
        f"device={args.device} log_dir={log_dir}",
        flush=True,
    )
    runner.learn(args.iterations, init_at_random_ep_len=True)
    print(
        f"[train simplified] complete: model_{runner.current_learning_iteration}.pt",
        flush=True,
    )


if __name__ == "__main__":
    main()
