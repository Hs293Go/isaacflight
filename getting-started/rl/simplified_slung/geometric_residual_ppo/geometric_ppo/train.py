"""Train residual PPO on the domain-randomized geometric-control task."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sim-root",
        type=Path,
        default=Path(
            os.environ.get(
                "AUTOMATICA_SIM_ROOT", Path(__file__).resolve().parents[1]
            )
        ),
        help="Directory containing the paper_sim package.",
    )
    parser.add_argument("--output", type=Path, default=Path("runs/residual_ppo_10pct"))
    parser.add_argument("--timesteps", type=int, default=1_000_000)
    parser.add_argument("--n-envs", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Existing PPO .zip checkpoint to continue training from.",
    )
    parser.add_argument("--trajectory", choices=["circle", "figure8", "mixed"], default="circle")
    parser.add_argument("--uncertainty", type=float, default=0.10)
    parser.add_argument("--episode-seconds", type=float, default=50.0)
    parser.add_argument("--linear-residual-limit", type=float, default=0.5)
    parser.add_argument("--angular-residual-limit", type=float, default=0.15)
    parser.add_argument("--action-filter-tau", type=float, default=0.10)
    parser.add_argument(
        "--reward-mode",
        choices=["absolute", "baseline_relative"],
        default="baseline_relative",
    )
    parser.add_argument(
        "--randomize-phase", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument("--attitude-weight", type=float, default=4.0)
    parser.add_argument("--action-weight-linear", type=float, default=0.05)
    parser.add_argument("--action-weight-angular", type=float, default=0.20)
    parser.add_argument("--action-rate-weight-linear", type=float, default=0.10)
    parser.add_argument("--action-rate-weight-angular", type=float, default=0.40)
    parser.add_argument("--gamma", type=float, default=0.9995)
    parser.add_argument("--n-steps", type=int, default=2048)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sys.path.insert(0, str(args.sim_root.expanduser().resolve()))

    from stable_baselines3 import PPO
    from stable_baselines3.common.callbacks import CheckpointCallback
    from stable_baselines3.common.env_checker import check_env
    from stable_baselines3.common.env_util import make_vec_env

    from geometric_ppo.env import ResidualGeometricEnv, RewardWeights

    args.output.mkdir(parents=True, exist_ok=True)
    env_kwargs = {
        "trajectory": args.trajectory,
        "uncertainty": args.uncertainty,
        "episode_seconds": args.episode_seconds,
        "linear_residual_limit": args.linear_residual_limit,
        "angular_residual_limit": args.angular_residual_limit,
        "action_filter_tau": args.action_filter_tau,
        "reward_mode": args.reward_mode,
        "randomize_phase": args.randomize_phase,
        "reward_weights": RewardWeights(
            attitude=args.attitude_weight,
            action_linear=args.action_weight_linear,
            action_angular=args.action_weight_angular,
            action_rate_linear=args.action_rate_weight_linear,
            action_rate_angular=args.action_rate_weight_angular,
        ),
    }
    check_env(ResidualGeometricEnv(**env_kwargs), warn=True)
    vec_env = make_vec_env(
        ResidualGeometricEnv,
        n_envs=args.n_envs,
        seed=args.seed,
        env_kwargs=env_kwargs,
    )
    checkpoint = CheckpointCallback(
        save_freq=max(100_000 // args.n_envs, 1),
        save_path=str(args.output / "checkpoints"),
        name_prefix="residual_ppo",
    )
    if args.resume is not None:
        model = PPO.load(
            args.resume,
            env=vec_env,
            tensorboard_log=str(args.output / "tensorboard"),
            device=args.device,
        )
    else:
        model = PPO(
            "MlpPolicy",
            vec_env,
            learning_rate=3e-4,
            n_steps=args.n_steps,
            batch_size=256,
            n_epochs=10,
            gamma=args.gamma,
            gae_lambda=0.95,
            clip_range=0.2,
            ent_coef=0.002,
            policy_kwargs={"net_arch": {"pi": [128, 128], "vf": [128, 128]}},
            tensorboard_log=str(args.output / "tensorboard"),
            verbose=1,
            seed=args.seed,
            device=args.device,
        )
    model.learn(
        total_timesteps=args.timesteps,
        callback=checkpoint,
        reset_num_timesteps=args.resume is None,
    )
    model.save(args.output / "final_model")
    (args.output / "config.json").write_text(
        json.dumps(
            {
                "sim_root": str(args.sim_root.expanduser().resolve()),
                "timesteps": args.timesteps,
                "n_envs": args.n_envs,
                "seed": args.seed,
                "resume": str(args.resume.resolve()) if args.resume else None,
                "trajectory": args.trajectory,
                "uncertainty": args.uncertainty,
                "episode_seconds": args.episode_seconds,
                "linear_residual_limit": args.linear_residual_limit,
                "angular_residual_limit": args.angular_residual_limit,
                "action_filter_tau": args.action_filter_tau,
                "reward_mode": args.reward_mode,
                "randomize_phase": args.randomize_phase,
                "attitude_weight": args.attitude_weight,
                "action_weight_linear": args.action_weight_linear,
                "action_weight_angular": args.action_weight_angular,
                "action_rate_weight_linear": args.action_rate_weight_linear,
                "action_rate_weight_angular": args.action_rate_weight_angular,
                "gamma": args.gamma,
                "n_steps": args.n_steps,
                "device": args.device,
            },
            indent=2,
        )
        + "\n"
    )
    vec_env.close()


if __name__ == "__main__":
    main()
