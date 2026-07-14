"""Plot a trained analytical policy on a level circular payload path.

The four panels mirror the fixed-length slung report while exposing the two new
quantities: deployed cable length and the normalized cable-angle coordinate ``r``.
The drone position is reconstructed exactly from the reduced coordinates as
``x_q = x_p + l*n``.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from rsl_rl.runners import OnPolicyRunner

from dynamics import ModelCfg, cable_direction, reference
from env import SimplifiedSlungEnv
from full_env import FullSlungEnv
from play import latest_checkpoint
from train import agent_cfg


def rollout(
    checkpoint: Path,
    device: str,
    laps: int,
    seed: int,
    full: bool = False,
    trajectory: str = "circle",
) -> tuple[dict, ModelCfg]:
    """Roll one deterministic level-circle mission and return numpy histories."""
    cfg = ModelCfg(
        vertical_amplitude=0.0,
        trajectory=trajectory,
        episode_length_s=laps * ModelCfg().lap_s + 1.0,
        length_disturbance_max=0.0,
    )
    env_cls = FullSlungEnv if full else SimplifiedSlungEnv
    env = env_cls(1, device, cfg, seed=seed)
    runner = OnPolicyRunner(env, agent_cfg(seed, 32), log_dir=None, device=device)
    runner.load(str(checkpoint), load_optimizer=False, map_location=device)
    policy = runner.get_inference_policy(device)
    obs = env.get_observations()
    steps = round(laps * cfg.lap_s / cfg.dt)
    history: dict[str, list[np.ndarray | float]] = {
        "payload": [],
        "drone": [],
        "drone_reference": [],
        "reference": [],
        "error": [],
        "length": [],
        "length_reference": [],
        "r_norm": [],
        "z_norm": [],
        "cbf_intervention": [],
    }
    if full:
        history["lift_specific"] = []
        history["tension_specific"] = []
    for _ in range(steps):
        with torch.inference_mode():
            action = policy(obs)
        obs, _reward, done, extras = env.step(action)
        if bool(done[0]):
            raise RuntimeError("circle rollout terminated before its requested horizon")
        ref = reference(env.phase, cfg)
        direction = cable_direction(env.r)
        drone = env.payload_position + env.length[:, None] * direction
        gravity_up = ref.acceleration.new_tensor([0.0, 0.0, cfg.gravity])
        required = ref.acceleration + gravity_up
        direction_ref = required / required.norm(dim=-1, keepdim=True)
        drone_ref = ref.position + ref.length[:, None] * direction_ref
        history["payload"].append(env.payload_position[0].cpu().numpy().copy())
        history["drone"].append(drone[0].cpu().numpy().copy())
        history["drone_reference"].append(drone_ref[0].cpu().numpy().copy())
        history["reference"].append(ref.position[0].cpu().numpy().copy())
        history["error"].append(float(extras["payload_err"][0]))
        history["length"].append(float(env.length[0]))
        history["length_reference"].append(float(ref.length[0]))
        history["r_norm"].append(float(extras["r_norm"][0]))
        history["z_norm"].append(float(env.z_safe[0].norm()))
        history["cbf_intervention"].append(float(extras["cbf_intervention"][0]))
        if full:
            history["lift_specific"].append(
                extras["lift_specific"][0].cpu().numpy().copy()
            )
            history["tension_specific"].append(
                float(extras["tension_specific"][0])
            )
    arrays = {name: np.asarray(values) for name, values in history.items()}
    arrays["time"] = np.arange(1, steps + 1) * cfg.dt
    return arrays, cfg


def plot(data: dict, cfg: ModelCfg, checkpoint: Path, out: Path) -> None:
    """Render the circle geometry and tracking/safety histories to ``out``."""
    payload = data["payload"]
    drone = data["drone"]
    drone_ref = data["drone_reference"]
    ref = data["reference"]
    time = data["time"]
    rms = math.sqrt(float(np.mean(data["error"] ** 2)))
    full = "lift_specific" in data
    rows = 3 if full else 2
    height = 10.0 if full else 8.0
    fig = plt.figure(figsize=(13.5, height), constrained_layout=True)
    fig.patch.set_facecolor("white")
    grid = fig.add_gridspec(rows, 2)
    ax_path = fig.add_subplot(grid[:, 0], projection="3d")
    ax_err = fig.add_subplot(grid[0, 1])
    ax_state = fig.add_subplot(grid[1, 1])

    ax_path.plot(
        ref[:, 0],
        ref[:, 1],
        ref[:, 2],
        color="darkorange",
        lw=3,
        label="payload reference",
    )
    ax_path.plot(
        payload[:, 0],
        payload[:, 1],
        payload[:, 2],
        color="crimson",
        lw=2,
        label="payload",
    )
    ax_path.plot(
        drone_ref[:, 0],
        drone_ref[:, 1],
        drone_ref[:, 2],
        color="black",
        ls="--",
        lw=1.5,
        label="level drone reference",
    )
    ax_path.plot(
        drone[:, 0],
        drone[:, 1],
        drone[:, 2],
        color="royalblue",
        lw=1.5,
        alpha=0.85,
        label="drone",
    )
    stride = max(len(time) // 16, 1)
    for k in range(0, len(time), stride):
        ax_path.plot(
            [payload[k, 0], drone[k, 0]],
            [payload[k, 1], drone[k, 1]],
            [payload[k, 2], drone[k, 2]],
            color="0.35",
            lw=0.8,
            alpha=0.35,
        )
    ax_path.scatter(*payload[0], color="black", s=28, label="start")
    ax_path.set_xlabel("east [m]")
    ax_path.set_ylabel("north [m]")
    ax_path.set_zlabel("up [m]")
    path_name = (
        "Tilted figure-eight" if cfg.trajectory == "tilted_figure8" else "Level circle"
    )
    ax_path.set_title(
        f"{path_name}: payload, variable cable, reconstructed drone"
    )
    ax_path.set_box_aspect((1.0, 1.0, 0.65))
    ax_path.legend(loc="upper left")

    ax_err.plot(time, data["error"], color="crimson", lw=1.8)
    ax_err.axhline(0.10, color="darkorange", ls="--", lw=1.2, label="10 cm")
    ax_err.set_ylabel(r"$\|x_p-x_p^*\|$ [m]")
    ax_err.set_xlabel("time [s]")
    ax_err.set_title(f"Payload tracking — RMS {rms:.3f} m")
    ax_err.grid(alpha=0.25)
    ax_altitude = ax_err.twinx()
    ax_altitude.plot(
        time,
        drone[:, 2],
        color="seagreen",
        lw=1.3,
        alpha=0.8,
        label=r"$z_q$",
    )
    ax_altitude.plot(
        time,
        drone_ref[:, 2],
        color="black",
        ls=":",
        lw=1.2,
        label=r"$z_q^*$",
    )
    ax_altitude.set_ylabel("drone altitude [m]", color="seagreen")
    handles, labels = ax_err.get_legend_handles_labels()
    alt_handles, alt_labels = ax_altitude.get_legend_handles_labels()
    ax_err.legend(handles + alt_handles, labels + alt_labels, ncol=3)

    ax_state.plot(
        time,
        data["length_reference"],
        color="darkorange",
        ls="--",
        lw=1.5,
        label=r"$l^*$",
    )
    ax_state.plot(time, data["length"], color="royalblue", lw=1.8, label=r"$l$")
    ax_state.set_xlabel("time [s]")
    ax_state.set_ylabel("cable length [m]", color="royalblue")
    ax_state.tick_params(axis="y", labelcolor="royalblue")
    ax_state.grid(alpha=0.25)
    angle = ax_state.twinx()
    angle.plot(time, data["r_norm"], color="seagreen", lw=1.5, label=r"$\|r\|$")
    angle.axhline(cfg.cbf_radius, color="goldenrod", ls="--", lw=1.2, label="CBF 0.65")
    angle.axhline(cfg.hard_radius, color="firebrick", ls=":", lw=1.5, label="hard 0.70")
    angle.set_ylabel(r"actual $\|r\|$", color="seagreen")
    angle.tick_params(axis="y", labelcolor="seagreen")
    lines = ax_state.lines + angle.lines
    labels = [line.get_label() for line in lines]
    ax_state.legend(lines, labels, loc="upper right", ncol=2)
    ax_state.set_title(
        f"Length loop and cable-angle safety — max ||r|| {data['r_norm'].max():.3f}"
    )

    if full:
        ax_input = fig.add_subplot(grid[2, 1])
        hover_f = (
            (cfg.payload_mass + cfg.drone_mass) / cfg.drone_mass * cfg.gravity
        )
        lift_ratio = data["lift_specific"] / hover_f
        tension_ratio = data["tension_specific"] / cfg.gravity
        ax_input.plot(time, lift_ratio[:, 0], lw=1.1, label=r"$\tilde f_{L,x}/f_h$")
        ax_input.plot(time, lift_ratio[:, 1], lw=1.1, label=r"$\tilde f_{L,y}/f_h$")
        ax_input.plot(time, lift_ratio[:, 2], lw=1.4, label=r"$\tilde f_{L,z}/f_h$")
        ax_input.plot(time, tension_ratio, lw=1.4, label=r"$\tilde\tau/g$")
        ax_input.axhline(1.0, color="black", lw=0.8, alpha=0.5)
        ax_input.axhline(
            1.0 - cfg.force_variation_z,
            color="royalblue",
            ls=":",
            lw=1.0,
        )
        ax_input.axhline(
            1.0 + cfg.force_variation_z,
            color="royalblue",
            ls=":",
            lw=1.0,
        )
        ax_input.axhline(
            1.0 - cfg.tension_variation,
            color="firebrick",
            ls="--",
            lw=1.0,
        )
        ax_input.axhline(
            1.0 + cfg.tension_variation,
            color="firebrick",
            ls="--",
            lw=1.0,
        )
        ax_input.set_xlabel("time [s]")
        ax_input.set_ylabel("input / hover value")
        ax_input.set_title("Applied physical inputs and hover-centered bounds")
        ax_input.grid(alpha=0.25)
        ax_input.legend(ncol=2, loc="upper right")

    system = "Full physical-input" if full else "Simplified effective-input"
    fig.suptitle(
        f"{system} variable-length slung load — {checkpoint.name}",
        fontsize=15,
        fontweight="bold",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=170, facecolor="white")
    plt.close(fig)
    print(f"trajectory plot -> {out.resolve()}")
    print(f"payload RMS={rms:.4f} m, max ||r||={data['r_norm'].max():.4f}")


def main() -> None:
    """Load a checkpoint, roll the level circle, and save its report plot."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--log_dir", default="train_out/simplified_slung")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--out", default="circle_rollout.png")
    parser.add_argument("--laps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=7)
    default_device = "cuda:0" if torch.cuda.is_available() else "cpu"
    parser.add_argument("--device", default=default_device)
    parser.add_argument(
        "--full", action="store_true", help="use full physical-input environment"
    )
    parser.add_argument(
        "--trajectory",
        choices=("circle", "tilted_figure8"),
        default="circle",
    )
    args = parser.parse_args()
    log_dir = Path(args.log_dir)
    checkpoint = (
        Path(args.checkpoint) if args.checkpoint else latest_checkpoint(log_dir)
    )
    data, cfg = rollout(
        checkpoint,
        args.device,
        args.laps,
        args.seed,
        full=args.full,
        trajectory=args.trajectory,
    )
    plot(data, cfg, checkpoint, Path(args.out))


if __name__ == "__main__":
    main()
