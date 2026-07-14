"""Train PPO on the full physical-input analytical slung-load equations."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from dynamics import ModelCfg
from full_env import FullSlungEnv
from train import agent_cfg


def main() -> None:
    """Train hover-centered lift/tension residuals on the full system."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=600)
    parser.add_argument("--steps", type=int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--log_dir", default="train_out/full_slung")
    parser.add_argument("--resume", default=None)
    parser.add_argument(
        "--trajectory",
        choices=("circle", "tilted_figure8"),
        default="circle",
    )
    parser.add_argument("--figure8_tilt_deg", type=float, default=25.0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    model_cfg = ModelCfg(
        trajectory=args.trajectory,
        figure8_tilt_deg=args.figure8_tilt_deg,
    )
    env = FullSlungEnv(args.num_envs, args.device, model_cfg, seed=args.seed)
    log_dir = Path(args.log_dir).resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg = agent_cfg(args.seed, args.steps)
    cfg["device"] = args.device
    runner = OnPolicyRunner(env, cfg, log_dir=str(log_dir), device=args.device)
    if args.resume:
        runner.load(args.resume)
    print(
        f"[train full] trajectory={args.trajectory} envs={args.num_envs} "
        f"iterations={args.iterations} "
        f"device={args.device} log_dir={log_dir}",
        flush=True,
    )
    runner.learn(args.iterations, init_at_random_ep_len=True)
    print(
        f"[train full] complete: model_{runner.current_learning_iteration}.pt",
        flush=True,
    )


if __name__ == "__main__":
    main()
