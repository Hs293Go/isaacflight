"""Train PPO to gate measured ``d_j`` compensation around geometric control."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("runs/dj_gated_ppo"))
    parser.add_argument("--timesteps", type=int, default=600_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--disturbance-source",
        choices=["measured", "ude", "ude-physical", "ude-physical-channels"],
        default="measured",
    )
    parser.add_argument("--episode-seconds", type=float, default=50.0)
    parser.add_argument("--uncertainty", type=float, default=0.10)
    parser.add_argument("--disturbance-limit", type=float, default=0.2)
    parser.add_argument("--measurement-noise-std", type=float, default=0.02)
    parser.add_argument("--dropout-probability", type=float, default=0.02)
    parser.add_argument("--filter-tau", type=float, default=0.15)
    parser.add_argument("--rate-limit", type=float, default=1.0)
    parser.add_argument("--max-compensation-fraction", type=float, default=0.5)
    parser.add_argument("--ramp-seconds", type=float, default=1.0)
    parser.add_argument("--ude-gain", type=float, default=0.5)
    parser.add_argument("--sensor-delay-seconds", type=float, default=0.04)
    parser.add_argument("--payload-velocity-noise-std", type=float, default=0.01)
    parser.add_argument("--angular-rate-noise-std", type=float, default=0.005)
    parser.add_argument("--cable-rate-noise-std", type=float, default=0.005)
    parser.add_argument("--length-rate-noise-std", type=float, default=0.005)
    parser.add_argument("--n-steps", type=int, default=2048)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_checker import check_env
    from stable_baselines3.common.env_util import make_vec_env

    from geometric_ppo.disturbance_env import DisturbanceGatedGeometricEnv
    from geometric_ppo.estimated_disturbance_env import EstimatedDisturbanceGatedEnv
    from geometric_ppo.physical_channel_env import PhysicalChannelGatedEnv
    from geometric_ppo.physical_disturbance_env import PhysicalDisturbanceGatedEnv

    env_class = {
        "measured": DisturbanceGatedGeometricEnv,
        "ude": EstimatedDisturbanceGatedEnv,
        "ude-physical": PhysicalDisturbanceGatedEnv,
        "ude-physical-channels": PhysicalChannelGatedEnv,
    }[args.disturbance_source]

    args.output.mkdir(parents=True, exist_ok=True)
    env_kwargs = {
        "trajectory": "circle",
        "episode_seconds": args.episode_seconds,
        "uncertainty": args.uncertainty,
        "reward_mode": "baseline_relative",
        "randomize_phase": True,
        "disturbance_limit": args.disturbance_limit,
        "measurement_noise_std": args.measurement_noise_std,
        "measurement_dropout_probability": args.dropout_probability,
        "disturbance_filter_tau": args.filter_tau,
        "disturbance_rate_limit": args.rate_limit,
        "max_compensation_fraction": args.max_compensation_fraction,
        "compensation_ramp_seconds": args.ramp_seconds,
    }
    if args.disturbance_source in {
        "ude",
        "ude-physical",
        "ude-physical-channels",
    }:
        env_kwargs.update(
            {
                "ude_gain": args.ude_gain,
                "sensor_delay_seconds": args.sensor_delay_seconds,
                "payload_velocity_noise_std": args.payload_velocity_noise_std,
                "angular_rate_noise_std": args.angular_rate_noise_std,
                "cable_rate_noise_std": args.cable_rate_noise_std,
                "length_rate_noise_std": args.length_rate_noise_std,
            }
        )
    check_env(env_class(**env_kwargs), warn=True)
    vec_env = make_vec_env(
        env_class,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs=env_kwargs,
    )
    checkpoint = CheckpointCallback(
        save_freq=max(100_000 // args.n_envs, 1),
        save_path=str(args.output / "checkpoints"),
        name_prefix="dj_gated_ppo",
    )
    model = PPO(
        "MlpPolicy",
        vec_env,
        learning_rate=1e-4,
        n_steps=args.n_steps,
        batch_size=256,
        n_epochs=5,
        gamma=0.9995,
        gae_lambda=0.95,
        clip_range=0.1,
        ent_coef=0.001,
        policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}},
        tensorboard_log=str(args.output / "tensorboard"),
        verbose=1,
        seed=args.seed,
        device=args.device,
    )
    model.learn(total_timesteps=args.timesteps, callback=checkpoint)
    model.save(args.output / "final_model")
    (args.output / "config.json").write_text(
        json.dumps(vars(args), indent=2, default=str) + "\n"
    )
    vec_env.close()


if __name__ == "__main__":
    main()
