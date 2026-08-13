"""Evaluate PPO-gated ``d_j`` compensation against geometric control alone."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--episode-seconds", type=float, default=50.0)
    parser.add_argument("--uncertainty", type=float, default=0.10)
    parser.add_argument(
        "--disturbance-source",
        choices=["measured", "ude", "ude-physical", "ude-physical-channels"],
        default="measured",
    )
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
    parser.add_argument("--output", type=Path, default=None)
    return parser.parse_args()


def rollout(env, model, seed: int, use_policy: bool) -> dict[str, float]:
    obs, _ = env.reset(seed=seed)
    position, attitude, cable, gates = [], [], [], []
    uav_attitude, lift_command = [], []
    inner_failure = False
    failure_time = -1.0
    terminated = False
    while True:
        if use_policy:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = -np.ones(env.action_space.shape, dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        position.append(info["position_error"])
        attitude_cosine = np.clip(1.0 - info["attitude_error"], -1.0, 1.0)
        attitude.append(float(np.degrees(np.arccos(attitude_cosine))))
        cable.append(info["cable_length_error"])
        gates.append(info["compensation_gate_mean"])
        uav_attitude.append(info.get("uav_attitude_error_max", 0.0))
        lift_command.append(info.get("lift_command_max", 0.0))
        if info.get("inner_realization_failure", False):
            inner_failure = True
            failure_time = info["time"]
        if terminated or truncated:
            break
    return {
        "position_rmse": float(np.sqrt(np.mean(np.square(position)))),
        "attitude_angle_mean_deg": float(np.mean(attitude)),
        "cable_length_rmse": float(np.sqrt(np.mean(np.square(cable)))),
        "gate_mean": float(np.mean(gates)),
        "uav_attitude_error_max": float(np.max(uav_attitude)),
        "lift_command_max": float(np.max(lift_command)),
        "inner_realization_failure": float(inner_failure),
        "failure_time": float(failure_time),
        "terminated": float(terminated),
    }


def summarize(rows: list[dict[str, float]]) -> dict[str, float]:
    return {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}


def main() -> None:
    args = parse_args()
    from stable_baselines3 import PPO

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

    kwargs = {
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
        kwargs.update(
            {
                "ude_gain": args.ude_gain,
                "sensor_delay_seconds": args.sensor_delay_seconds,
                "payload_velocity_noise_std": args.payload_velocity_noise_std,
                "angular_rate_noise_std": args.angular_rate_noise_std,
                "cable_rate_noise_std": args.cable_rate_noise_std,
                "length_rate_noise_std": args.length_rate_noise_std,
            }
        )
    model = PPO.load(args.model)
    policy_env = env_class(**kwargs)
    baseline_env = env_class(**kwargs)
    policy_rows = [
        rollout(policy_env, model, args.seed + index, True)
        for index in range(args.episodes)
    ]
    baseline_rows = [
        rollout(baseline_env, model, args.seed + index, False)
        for index in range(args.episodes)
    ]
    policy = summarize(policy_rows)
    baseline = summarize(baseline_rows)
    paired = {}
    for key in ["position_rmse", "attitude_angle_mean_deg", "cable_length_rmse"]:
        policy_values = np.array([row[key] for row in policy_rows])
        baseline_values = np.array([row[key] for row in baseline_rows])
        delta = policy_values - baseline_values
        paired[key] = {
            "mean_delta": float(np.mean(delta)),
            "std_delta": float(np.std(delta)),
            "change_percent": float(
                100.0 * np.mean(delta) / max(abs(np.mean(baseline_values)), 1e-12)
            ),
            "win_rate": float(np.mean(policy_values < baseline_values)),
        }
    result = {
        "model": str(args.model.resolve()),
        "episodes": args.episodes,
        "seed": args.seed,
        "disturbance_source": args.disturbance_source,
        "episode_seconds": args.episode_seconds,
        "uncertainty": args.uncertainty,
        "disturbance_limit": args.disturbance_limit,
        "measurement_noise_std": args.measurement_noise_std,
        "dropout_probability": args.dropout_probability,
        "filter_tau": args.filter_tau,
        "rate_limit": args.rate_limit,
        "max_compensation_fraction": args.max_compensation_fraction,
        "ramp_seconds": args.ramp_seconds,
        "policy": policy,
        "baseline": baseline,
        "paired": paired,
        "change_percent": {
            key: values["change_percent"] for key, values in paired.items()
        },
        "episodes_policy": policy_rows,
        "episodes_baseline": baseline_rows,
    }
    print(json.dumps(result, indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
