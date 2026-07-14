"""Evaluate PPO on the full physical-input analytical equations."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from rsl_rl.runners import OnPolicyRunner

from dynamics import ModelCfg
from full_env import FullSlungEnv
from play import latest_checkpoint
from train import agent_cfg


def main() -> None:
    """Report tracking, safety, and physical-input ranges."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--num_envs", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=7)
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default_device)
    parser.add_argument("--log_dir", default="train_out/full_slung")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument(
        "--trajectory",
        choices=("circle", "tilted_figure8"),
        default="circle",
    )
    parser.add_argument("--figure8_tilt_deg", type=float, default=25.0)
    args = parser.parse_args()

    cfg = ModelCfg(
        trajectory=args.trajectory,
        figure8_tilt_deg=args.figure8_tilt_deg,
    )
    env = FullSlungEnv(args.num_envs, args.device, cfg, seed=args.seed)
    runner = OnPolicyRunner(
        env, agent_cfg(args.seed, 32), log_dir=None, device=args.device
    )
    checkpoint = (
        Path(args.checkpoint)
        if args.checkpoint
        else latest_checkpoint(Path(args.log_dir))
    )
    runner.load(str(checkpoint), load_optimizer=False, map_location=args.device)
    policy = runner.get_inference_policy(args.device)
    obs = env.get_observations()
    err_sq = torch.zeros(args.num_envs, device=args.device)
    max_r = torch.zeros(args.num_envs, device=args.device)
    cbf_steps = torch.zeros(args.num_envs, device=args.device)
    survived = torch.zeros(
        args.num_envs, dtype=torch.bool, device=args.device
    )
    lift_min = torch.full((3,), torch.inf, device=args.device)
    lift_max = torch.full((3,), -torch.inf, device=args.device)
    tension_min = torch.tensor(torch.inf, device=args.device)
    tension_max = torch.tensor(-torch.inf, device=args.device)
    for _ in range(cfg.max_episode_length):
        with torch.inference_mode():
            action = policy(obs)
        obs, _reward, done, extras = env.step(action)
        err_sq += extras["payload_err"].square()
        max_r = torch.maximum(max_r, extras["r_norm"])
        cbf_steps += (extras["cbf_intervention"] > 1e-5).float()
        survived |= done & extras["time_outs"]
        lift = extras["lift_specific"]
        tension = extras["tension_specific"]
        lift_min = torch.minimum(lift_min, lift.amin(dim=0))
        lift_max = torch.maximum(lift_max, lift.amax(dim=0))
        tension_min = torch.minimum(tension_min, tension.amin())
        tension_max = torch.maximum(tension_max, tension.amax())
    rms = torch.sqrt(err_sq / cfg.max_episode_length)
    cbf_percent = float(cbf_steps.mean() / cfg.max_episode_length) * 100.0
    print(f"checkpoint={checkpoint}")
    print(
        f"trajectory={cfg.trajectory}, figure8_tilt={cfg.figure8_tilt_deg:.1f} deg"
    )
    print(f"payload RMS: {float(rms.mean()):.4f} m")
    print(f"maximum ||r||: {float(max_r.max()):.4f} (hard {cfg.hard_radius})")
    print(f"CBF intervention: {cbf_percent:.2f}%")
    print(f"survival: {float(survived.float().mean()) * 100:.1f}%")
    print(f"lift-specific component range: {lift_min.tolist()} .. {lift_max.tolist()}")
    print(
        "tension-specific range: "
        f"{float(tension_min):.3f} .. {float(tension_max):.3f} m/s^2"
    )


if __name__ == "__main__":
    main()
