"""Evaluate a trained residual policy against the zero-residual baseline."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument(
        "--sim-root",
        type=Path,
        default=Path(
            os.environ.get(
                "AUTOMATICA_SIM_ROOT", Path(__file__).resolve().parents[1]
            )
        ),
    )
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--seed", type=int, default=100)
    parser.add_argument("--trajectory", choices=["circle", "figure8", "mixed"], default="circle")
    parser.add_argument("--uncertainty", type=float, default=0.10)
    parser.add_argument("--episode-seconds", type=float, default=50.0)
    parser.add_argument("--linear-residual-limit", type=float, default=0.5)
    parser.add_argument("--angular-residual-limit", type=float, default=0.15)
    parser.add_argument("--action-filter-tau", type=float, default=0.10)
    parser.add_argument(
        "--randomize-phase", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON results file.")
    return parser.parse_args()


def rollout(env, model, seed: int, use_policy: bool) -> dict[str, float]:
    obs, reset_info = env.reset(seed=seed)
    position_errors: list[float] = []
    attitude_errors: list[float] = []
    cable_length_errors: list[float] = []
    action_norms: list[float] = []
    total_reward = 0.0
    while True:
        if use_policy:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = np.zeros(env.action_space.shape, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        position_errors.append(info["position_error"])
        attitude_errors.append(
            float(np.degrees(np.arccos(np.clip(1.0 - info["attitude_error"], -1.0, 1.0))))
        )
        cable_length_errors.append(info["cable_length_error"])
        action_norms.append(float(np.linalg.norm(action)))
        if terminated or truncated:
            break
    return {
        "return": total_reward,
        "position_rmse": float(np.sqrt(np.mean(np.square(position_errors)))),
        "position_max": float(np.max(position_errors)),
        "attitude_angle_mean_deg": float(np.mean(attitude_errors)),
        "cable_length_rmse": float(np.sqrt(np.mean(np.square(cable_length_errors)))),
        "action_norm_mean": float(np.mean(action_norms)),
        "terminated": float(terminated),
        "mass_scale": float(reset_info["mass_scale"]),
    }


def summarize(label: str, rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    print(label)
    summary = {}
    for key in [
        "return",
        "position_rmse",
        "position_max",
        "attitude_angle_mean_deg",
        "cable_length_rmse",
        "action_norm_mean",
        "terminated",
    ]:
        values = np.array([row[key] for row in rows])
        print(f"  {key:18s} {values.mean():10.5f} +/- {values.std():.5f}")
        summary[key] = {"mean": float(values.mean()), "std": float(values.std())}
    return summary


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.sim_root.expanduser().resolve()))

    from stable_baselines3 import PPO
    from geometric_ppo.env import ResidualGeometricEnv

    model = PPO.load(args.model)
    env_kwargs = {
        "trajectory": args.trajectory,
        "uncertainty": args.uncertainty,
        "episode_seconds": args.episode_seconds,
        "linear_residual_limit": args.linear_residual_limit,
        "angular_residual_limit": args.angular_residual_limit,
        "action_filter_tau": args.action_filter_tau,
        "reward_mode": "baseline_relative",
        "randomize_phase": args.randomize_phase,
    }
    policy_env = ResidualGeometricEnv(**env_kwargs)
    baseline_env = ResidualGeometricEnv(**env_kwargs)
    policy_rows, baseline_rows = [], []
    for episode in range(args.episodes):
        seed = args.seed + episode
        policy_rows.append(rollout(policy_env, model, seed, True))
        baseline_rows.append(rollout(baseline_env, model, seed, False))
    policy_summary = summarize("Residual PPO", policy_rows)
    baseline_summary = summarize("Geometric baseline (zero residual)", baseline_rows)
    paired = {}
    for key in ["position_rmse", "position_max", "attitude_angle_mean_deg", "cable_length_rmse"]:
        p = np.array([row[key] for row in policy_rows])
        b = np.array([row[key] for row in baseline_rows])
        delta = p - b
        paired[key] = {
            "mean_delta": float(delta.mean()),
            "std_delta": float(delta.std()),
            "change_percent": float(100.0 * delta.mean() / max(abs(b.mean()), 1e-12)),
            "win_rate": float(np.mean(p < b)),
        }
    print("Paired PPO change relative to baseline (negative is better for costs)")
    for key, values in paired.items():
        print(f"  {key:24s} {values['change_percent']:+9.2f}%")

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            json.dumps(
                {
                    "model": str(args.model.resolve()),
                    "episodes": args.episodes,
                    "seed": args.seed,
                    "trajectory": args.trajectory,
                    "uncertainty": args.uncertainty,
                    "episode_seconds": args.episode_seconds,
                    "linear_residual_limit": args.linear_residual_limit,
                    "angular_residual_limit": args.angular_residual_limit,
                    "action_filter_tau": args.action_filter_tau,
                    "randomize_phase": args.randomize_phase,
                    "policy": policy_summary,
                    "baseline": baseline_summary,
                    "paired": paired,
                    "episodes_policy": policy_rows,
                    "episodes_baseline": baseline_rows,
                },
                indent=2,
            )
            + "\n"
        )


if __name__ == "__main__":
    main()
