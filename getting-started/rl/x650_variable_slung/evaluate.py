"""Deterministically evaluate an X650 variable-cable PPO checkpoint."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("checkpoint")
parser.add_argument("--num_envs", type=int, default=256)
parser.add_argument("--steps", type=int, default=1000)
parser.add_argument("--seed", type=int, default=43)
parser.add_argument(
    "--trajectory", choices=("circle", "tilted_figure8"), default="circle"
)
parser.add_argument("--plot", type=Path, help="write a representative rollout plot")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)
from isaacsim.core.utils.prims import define_prim, get_prim_at_path  # noqa: E402
from isaacsim.core.utils.stage import get_current_stage  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402

from isaacflight import VariableLengthPayloadCfg  # noqa: E402
from isaacflight.examples.x650_slung_task import (  # noqa: E402
    VariableCableTaskCfg,
    VariableCableTrackTask,
    variable_cable_reference,
)
from isaacflight.lab.x650_slung_env import (  # noqa: E402
    X650VariableSlungEnv,
    X650VariableSlungEnvCfg,
)

_PATH_MARKERS = 64


class _ShowcaseEnv(X650VariableSlungEnv):
    """Windowed eval with the payload reference drawn in every environment."""

    def _setup_scene(self):
        super()._setup_scene()
        stage = get_current_stage()
        phase = torch.linspace(
            0.0,
            2.0 * math.pi,
            _PATH_MARKERS + 1,
            device=self.device,
        )[:-1]
        reference = variable_cable_reference(phase, self.task.cfg)
        points = reference.position.detach().cpu().tolist()
        color = Gf.Vec3f(0.95, 0.45, 0.08)
        for env_index, origin in enumerate(
            self.scene.env_origins.detach().cpu().tolist()
        ):
            path = f"/World/reference_paths/env_{env_index}"
            define_prim(path, "Xform")
            xform = UsdGeom.Xformable(get_prim_at_path(path))
            xform.AddTranslateOp().Set(Gf.Vec3d(*origin))
            for marker_index, point in enumerate(points):
                marker = UsdGeom.Sphere.Define(
                    stage, f"{path}/marker_{marker_index}"
                )
                marker.CreateRadiusAttr(0.025)
                marker.CreateDisplayColorAttr([color])
                UsdGeom.Xformable(marker).AddTranslateOp().Set(Gf.Vec3d(*point))


cfg = X650VariableSlungEnvCfg()
cfg.scene.num_envs = args.num_envs
cfg.scene.env_spacing = 5.0
cfg.sim.device = args.device
cfg.sim.dt = 0.004
cfg.sim.render_interval = 2
cfg.decimation = 2
cfg.episode_length_s = 12.0
cfg.seed = args.seed
cfg.airframe = "x650"
cfg.payload = VariableLengthPayloadCfg()
cfg.robot.actuators = {
    "winch": ImplicitActuatorCfg(
        joint_names_expr=["joint_winch"],
        effort_limit_sim=15.0,
        stiffness=0.0,
        damping=0.0,
    )
}
task_cfg = VariableCableTaskCfg(trajectory=args.trajectory)
cfg.task_factory = lambda n, d: VariableCableTrackTask(
    n, d, dt=cfg.sim.dt * cfg.decimation, cfg=task_cfg
)

# Frame the full environment grid for the live RTX showcase. Headless evaluation
# uses the same camera values harmlessly, but skips the reference-path furniture.
cols = math.ceil(math.sqrt(args.num_envs))
reach = (cols - 1) / 2.0 * cfg.scene.env_spacing + task_cfg.radius + 2.0
cfg.viewer.eye = (-1.1 * reach, -1.1 * reach, 0.8 * reach + 3.0)
cfg.viewer.lookat = (0.0, 0.0, task_cfg.altitude + 0.5)

agent_cfg = RslRlOnPolicyRunnerCfg(
    seed=42,
    device=args.device,
    num_steps_per_env=32,
    max_iterations=1,
    save_interval=100,
    experiment_name="x650_variable_slung",
    obs_groups={"policy": ["policy"], "critic": ["policy"]},
    policy=RslRlPpoActorCriticCfg(
        init_noise_std=0.15,
        actor_obs_normalization=True,
        critic_obs_normalization=True,
        actor_hidden_dims=[256, 256, 128],
        critic_hidden_dims=[256, 256, 128],
        activation="elu",
    ),
    algorithm=RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.002,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.999,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    ),
)

env_type = X650VariableSlungEnv if args.headless else _ShowcaseEnv
raw = env_type(cfg)
env = RslRlVecEnvWrapper(raw)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
runner.load(args.checkpoint, load_optimizer=False)
policy = runner.get_inference_policy(device=args.device)
obs = env.get_observations()
alive = torch.ones(args.num_envs, dtype=torch.bool, device=args.device)
failed = torch.zeros(args.num_envs, dtype=torch.bool, device=args.device)
life = torch.zeros(args.num_envs, device=args.device)
err_sq = torch.zeros(args.num_envs, device=args.device)
samples = torch.zeros(args.num_envs, device=args.device)
max_r = torch.zeros((), device=args.device)
min_length = torch.full((), torch.inf, device=args.device)
max_length = torch.full((), -torch.inf, device=args.device)
causes = {name: 0 for name in ("ground", "diverge", "angle")}
history: dict[str, list[torch.Tensor | float]] = {
    name: []
    for name in (
        "payload",
        "payload_reference",
        "drone",
        "drone_reference",
        "payload_error",
        "length",
        "length_reference",
        "r_norm",
    )
}
for _ in range(args.steps):
    record = args.plot is not None and bool(alive[0])
    with torch.inference_mode():
        obs, _, dones, _ = env.step(policy(obs))
    task = raw.task
    active = alive.float()
    err_sq += task._payload_err.square() * active
    samples += active
    life += active
    max_r = torch.maximum(max_r, task._r_norm.max())
    state = raw._vehicle.read_state()
    min_length = torch.minimum(min_length, state.cable_length.min())
    max_length = torch.maximum(max_length, state.cable_length.max())
    first_done = alive & dones.bool()
    safety_done = torch.zeros_like(first_done)
    for name in causes:
        cause_done = getattr(task, f"_done_{name}") & first_done
        safety_done |= cause_done
        causes[name] += int(cause_done.sum())
    failed |= safety_done
    if record:
        ref = task.reference()
        drone_ref, _ = task.drone_reference(ref)
        history["payload"].append(state.payload_position[0].detach().cpu())
        history["payload_reference"].append(ref.position[0].detach().cpu())
        history["drone"].append(state.position[0].detach().cpu())
        history["drone_reference"].append(drone_ref[0].detach().cpu())
        history["payload_error"].append(float(task._payload_err[0]))
        history["length"].append(float(state.cable_length[0]))
        history["length_reference"].append(float(ref.length[0]))
        history["r_norm"].append(float(task._r_norm[0]))
    alive &= ~dones.bool()

rms = torch.sqrt(err_sq.sum() / samples.sum().clamp_min(1.0))
print(
    f"[eval] checkpoint={args.checkpoint} steps={args.steps} "
    f"survival={float((~failed).float().mean()):.3f} "
    f"mean_life={float(life.mean()):.1f} payload_rms={float(rms):.3f}m "
    f"max_r={float(max_r):.3f} "
    f"length=[{float(min_length):.3f}, {float(max_length):.3f}] "
    f"causes={causes}",
    flush=True,
)
if args.plot is not None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = {
        name: torch.stack(values).numpy()
        if values and isinstance(values[0], torch.Tensor)
        else values
        for name, values in history.items()
    }
    time = torch.arange(1, len(history["length"]) + 1).numpy() * raw.step_dt
    payload = data["payload"]
    payload_ref = data["payload_reference"]
    drone = data["drone"]
    drone_ref = data["drone_reference"]
    fig = plt.figure(figsize=(13.5, 8.0), constrained_layout=True)
    grid = fig.add_gridspec(2, 2)
    path = fig.add_subplot(grid[:, 0], projection="3d")
    error = fig.add_subplot(grid[0, 1])
    cable = fig.add_subplot(grid[1, 1])
    path.plot(*payload_ref.T, color="darkorange", lw=3, label="payload reference")
    path.plot(*payload.T, color="crimson", lw=2, label="payload")
    path.plot(*drone_ref.T, color="black", ls="--", lw=1.5, label="drone reference")
    path.plot(*drone.T, color="royalblue", lw=1.5, label="drone")
    stride = max(len(time) // 16, 1)
    for k in range(0, len(time), stride):
        path.plot(
            [payload[k, 0], drone[k, 0]],
            [payload[k, 1], drone[k, 1]],
            [payload[k, 2], drone[k, 2]],
            color="0.35",
            lw=0.8,
            alpha=0.35,
        )
    path.set(xlabel="east [m]", ylabel="north [m]", zlabel="up [m]")
    path.set_title(f"PhysX X650 — {args.trajectory.replace('_', ' ')}")
    path.set_box_aspect((1.0, 1.0, 0.65))
    path.legend(loc="upper left")
    error.plot(time, data["payload_error"], color="crimson", lw=1.8)
    error.set(xlabel="time [s]", ylabel="payload error [m]")
    error.set_title(f"Payload tracking — RMS {float(rms):.3f} m")
    error.grid(alpha=0.25)
    altitude = error.twinx()
    altitude.plot(time, drone[:, 2], color="seagreen", lw=1.3, label=r"$z_q$")
    altitude.plot(
        time, drone_ref[:, 2], color="black", ls=":", lw=1.2, label=r"$z_q^*$"
    )
    altitude.set_ylabel("drone altitude [m]", color="seagreen")
    altitude.legend(loc="upper right")
    cable.plot(
        time,
        data["length_reference"],
        color="darkorange",
        ls="--",
        lw=1.5,
        label=r"$l^*$",
    )
    cable.plot(time, data["length"], color="royalblue", lw=1.8, label=r"$l$")
    cable.set(xlabel="time [s]", ylabel="cable length [m]")
    cable.grid(alpha=0.25)
    angle = cable.twinx()
    angle.plot(time, data["r_norm"], color="seagreen", lw=1.5, label=r"$\|r\|$")
    angle.axhline(0.7, color="firebrick", ls=":", lw=1.5, label="limit 0.7")
    angle.set_ylabel(r"cable angle coordinate $\|r\|$", color="seagreen")
    lines = cable.lines + angle.lines
    cable.legend(lines, [line.get_label() for line in lines], loc="upper right")
    cable.set_title(f"Cable loop — max ||r|| {float(max_r):.3f}")
    args.plot.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.plot, dpi=180)
    plt.close(fig)
    print(f"[eval] plot={args.plot}", flush=True)
env.close()
sim_app.close()
