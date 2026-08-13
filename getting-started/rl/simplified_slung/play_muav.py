"""Evaluate a trained MUAV analytical policy without exploration noise."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from muav_dynamics import MuavModelCfg
from muav_env import MuavSlungEnv
from train_muav import agent_cfg


def latest_checkpoint(log_dir: Path) -> Path:
    """Return the highest-iteration checkpoint in ``log_dir``."""
    checkpoints = sorted(
        log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])
    )
    if not checkpoints:
        raise FileNotFoundError(f"no model_*.pt under {log_dir}")
    return checkpoints[-1]


def main() -> None:
    """Roll complete episodes and report payload-pose tracking metrics."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=7)
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--log_dir", default="train_out/muav_slung_pureppo")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--trajectory",
        choices=("hover", "circular", "circular_yaw_aligned", "circular_gate"),
        default="circular",
    )
    args = parser.parse_args()

    cfg = MuavModelCfg(trajectory=args.trajectory)
    env = MuavSlungEnv(args.num_envs, args.device, cfg, seed=args.seed)
    runner = OnPolicyRunner(
        env,
        agent_cfg(
            argparse.Namespace(
                seed=args.seed,
                steps=32,
                actor_hidden_dims=None,
                critic_hidden_dims=None,
                init_std=0.02,
                learning_rate=5.0e-5,
                clip_param=0.05,
                desired_kl=0.003,
                entropy_coef=0.0,
                num_learning_epochs=3,
                num_mini_batches=8,
            )
        ),
        log_dir=None,
        device=args.device,
    )
    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint
        else latest_checkpoint(Path(args.log_dir))
    )
    runner.load(str(checkpoint), load_optimizer=False, map_location=args.device)
    policy = runner.get_inference_policy(args.device)
    obs = env.get_observations()
    pos_sq = torch.zeros(args.num_envs, device=args.device)
    att_sq = torch.zeros(args.num_envs, device=args.device)
    max_r = torch.zeros(args.num_envs, device=args.device)
    survived = torch.zeros(args.num_envs, dtype=torch.bool, device=args.device)
    for _ in range(cfg.max_episode_length):
        with torch.inference_mode():
            action = policy(obs)
        obs, _reward, done, extras = env.step(action)
        pos_sq += extras["payload_err"].square()
        att_sq += extras["attitude_err"].square()
        max_r = torch.maximum(max_r, extras["max_r"])
        survived |= done & extras["time_outs"]
    payload_rms = torch.sqrt(pos_sq / cfg.max_episode_length)
    attitude_rms = torch.sqrt(att_sq / cfg.max_episode_length)
    print(f"checkpoint={checkpoint}")
    print(f"trajectory={cfg.trajectory}")
    print(f"payload RMS: {float(payload_rms.mean()):.4f} m")
    print(f"attitude RMS: {float(attitude_rms.mean()):.4f} rad")
    print(f"maximum ||r_j||: {float(max_r.max()):.4f} (hard limit {cfg.hard_r_norm})")
    print(f"survival: {float(survived.float().mean()) * 100:.1f}%")


if __name__ == "__main__":
    main()
