"""Export training, evaluation, and representative-rollout plots."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--evaluation", type=Path, required=True)
    parser.add_argument("--tensorboard", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--episode-seconds", type=float, default=20.0)
    parser.add_argument("--trajectory", choices=["circle", "figure8"], default="circle")
    parser.add_argument("--uncertainty", type=float, default=0.10)
    parser.add_argument("--linear-residual-limit", type=float, default=0.5)
    parser.add_argument("--angular-residual-limit", type=float, default=0.15)
    parser.add_argument("--action-filter-tau", type=float, default=0.10)
    parser.add_argument(
        "--randomize-phase", action=argparse.BooleanOptionalAction, default=True
    )
    parser.add_argument(
        "--sim-root",
        type=Path,
        default=Path(
            os.environ.get(
                "AUTOMATICA_SIM_ROOT", Path(__file__).resolve().parents[1]
            )
        ),
    )
    return parser.parse_args()


def plot_training(log_dir: Path, output: Path) -> None:
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    event_files = sorted(log_dir.rglob("events.out.tfevents.*"))
    if not event_files:
        raise FileNotFoundError(f"No TensorBoard event file under {log_dir}")
    accumulator = EventAccumulator(str(event_files[-1])).Reload()
    requested = [
        ("rollout/ep_rew_mean", "Episode reward"),
        ("train/explained_variance", "Explained variance"),
        ("train/std", "Policy standard deviation"),
    ]
    available_tags = set(accumulator.Tags().get("scalars", []))
    available = [item for item in requested if item[0] in available_tags]
    if not available:
        raise ValueError(f"No requested scalar tags in {event_files[-1]}")
    fig, axes = plt.subplots(
        len(available), 1, figsize=(9, 3 * len(available)), sharex=True
    )
    axes = np.atleast_1d(axes)
    for axis, (tag, label) in zip(axes, available):
        events = accumulator.Scalars(tag)
        axis.plot([event.step for event in events], [event.value for event in events], lw=1.8)
        axis.set_ylabel(label)
        axis.grid(alpha=0.3)
    axes[-1].set_xlabel("Cumulative environment steps")
    fig.suptitle("Residual PPO training progress")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def plot_evaluation(evaluation_path: Path, output: Path) -> None:
    data = json.loads(evaluation_path.read_text())
    policy, baseline = data["policy"], data["baseline"]
    metrics = [
        ("position_rmse", "Position RMSE (m)"),
        ("position_max", "Peak position error (m)"),
        ("attitude_angle_mean_deg", "Mean attitude angle (deg)"),
        ("return", "Episode return"),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    colors = ["#777777", "#2574A9"]
    for axis, (key, title) in zip(axes.flat, metrics):
        means = [baseline[key]["mean"], policy[key]["mean"]]
        errors = [baseline[key]["std"], policy[key]["std"]]
        axis.bar(["Geometric", "Residual PPO"], means, yerr=errors, color=colors, capsize=5)
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.3)
    fig.suptitle(f"Paired evaluation over {data['episodes']} randomized episodes")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def rollout(env, model, seed: int, use_policy: bool) -> dict[str, np.ndarray | dict]:
    obs, reset_info = env.reset(seed=seed)
    log = {key: [] for key in ["t", "x", "x_d", "e_p", "attitude_deg", "action"]}
    while True:
        traj = env._trajectory()
        log["t"].append(env.t)
        log["x"].append(env.state["x_p"].copy())
        log["x_d"].append(traj["x_p_d"].copy())
        if use_policy:
            action, _ = model.predict(obs, deterministic=True)
        else:
            action = np.zeros(6, dtype=np.float32)
        obs, _, terminated, truncated, info = env.step(action)
        log["e_p"].append(info["position_error"])
        log["attitude_deg"].append(
            np.degrees(np.arccos(np.clip(1.0 - info["attitude_error"], -1.0, 1.0)))
        )
        log["action"].append(env.previous_action.copy())
        if terminated or truncated:
            break
    result = {key: np.asarray(value) for key, value in log.items()}
    result["domain"] = reset_info
    return result


def plot_rollout(
    model_path: Path,
    sim_root: Path,
    seed: int,
    output: Path,
    episode_seconds: float = 20.0,
    env_kwargs: dict | None = None,
) -> None:
    sys.path.insert(0, str(sim_root.expanduser().resolve()))
    from stable_baselines3 import PPO
    from geometric_ppo.env import ResidualGeometricEnv

    model = PPO.load(model_path)
    env_kwargs = dict(env_kwargs or {})
    env_kwargs["episode_seconds"] = episode_seconds
    ppo = rollout(ResidualGeometricEnv(**env_kwargs), model, seed, True)
    baseline = rollout(ResidualGeometricEnv(**env_kwargs), model, seed, False)
    t = ppo["t"]
    fig = plt.figure(figsize=(12, 9))
    ax_path = fig.add_subplot(2, 2, 1, projection="3d")
    ax_path.plot(*ppo["x_d"].T, "k--", label="Desired")
    ax_path.plot(*baseline["x"].T, color="#777777", label="Geometric")
    ax_path.plot(*ppo["x"].T, color="#2574A9", label="Residual PPO")
    ax_path.set_title("Payload trajectory")
    ax_path.set_xlabel("x (m)")
    ax_path.set_ylabel("y (m)")
    ax_path.set_zlabel("z (m)")
    ax_path.legend()

    ax_error = fig.add_subplot(2, 2, 2)
    ax_error.plot(t, baseline["e_p"], color="#777777", label="Geometric")
    ax_error.plot(t, ppo["e_p"], color="#2574A9", label="Residual PPO")
    ax_error.set_title("Position tracking error")
    ax_error.set_xlabel("Time (s)")
    ax_error.set_ylabel(r"$\|e_p\|$ (m)")
    ax_error.grid(alpha=0.3)
    ax_error.legend()

    ax_att = fig.add_subplot(2, 2, 3)
    ax_att.plot(t, baseline["attitude_deg"], color="#777777", label="Geometric")
    ax_att.plot(t, ppo["attitude_deg"], color="#2574A9", label="Residual PPO")
    ax_att.set_title("Payload attitude error")
    ax_att.set_xlabel("Time (s)")
    ax_att.set_ylabel("Angle (deg)")
    ax_att.grid(alpha=0.3)
    ax_att.legend()

    ax_action = fig.add_subplot(2, 2, 4)
    for index in range(6):
        label = rf"$a_{{{index + 1}}}$"
        ax_action.plot(t, ppo["action"][:, index], lw=1.0, label=label)
    ax_action.set_title("Normalized PPO residual action")
    ax_action.set_xlabel("Time (s)")
    ax_action.set_ylabel("Action")
    ax_action.grid(alpha=0.3)
    ax_action.legend(ncol=3, fontsize=8)

    domain = ppo["domain"]
    fig.suptitle(
        f"Paired rollout seed {seed}: mass scale={domain['mass_scale']:.3f}, "
        f"inertia scales={np.asarray(domain['inertia_scale']).round(3)}, "
        f"phase={domain['trajectory_phase']:.2f} s, duration={episode_seconds:g} s"
    )
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    plot_training(args.tensorboard, args.output / "training_curves.png")
    plot_evaluation(args.evaluation, args.output / "evaluation_comparison.png")
    plot_rollout(
        args.model,
        args.sim_root,
        args.seed,
        args.output / f"rollout_seed_{args.seed}.png",
        args.episode_seconds,
        {
            "trajectory": args.trajectory,
            "uncertainty": args.uncertainty,
            "linear_residual_limit": args.linear_residual_limit,
            "angular_residual_limit": args.angular_residual_limit,
            "action_filter_tau": args.action_filter_tau,
            "reward_mode": "baseline_relative",
            "randomize_phase": args.randomize_phase,
        },
    )
    print(f"Plots written to {args.output.resolve()}")


if __name__ == "__main__":
    main()
