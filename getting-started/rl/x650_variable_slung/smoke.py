"""Headless PhysX smoke test for the X650 active-cable environment."""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--steps", type=int, default=100)
parser.add_argument("--action_std", type=float, default=0.0)
parser.add_argument("--hover", action="store_true")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
import torch  # noqa: E402

from isaacflight import VariableLengthPayloadCfg  # noqa: E402
from isaacflight.examples.x650_slung_task import (  # noqa: E402
    VariableCableTaskCfg,
    VariableCableTrackTask,
)
from isaacflight.lab.x650_slung_env import (  # noqa: E402
    X650VariableSlungEnv,
    X650VariableSlungEnvCfg,
)

out = Path("/tmp/isaacflight_x650_variable_slung_smoke.txt")  # noqa: S108
try:
    cfg = X650VariableSlungEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.sim.dt = 0.004
    cfg.decimation = 2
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
    task_cfg = VariableCableTaskCfg(
        radius=0.0 if args.hover else 1.0,
        length_amplitude=0.0 if args.hover else 0.25,
    )
    cfg.task_factory = lambda n, d: VariableCableTrackTask(
        n, d, dt=cfg.sim.dt * cfg.decimation, cfg=task_cfg
    )
    env = X650VariableSlungEnv(cfg)
    obs, _ = env.reset()
    terminated_total = torch.zeros((), dtype=torch.int64, device=env.device)
    causes = {
        name: torch.zeros_like(terminated_total)
        for name in (
            "ground", "diverge", "angle", "length_low", "length_high"
        )
    }
    max_r = torch.zeros((), device=env.device)
    min_length = torch.full((), torch.inf, device=env.device)
    max_length = torch.full((), -torch.inf, device=env.device)
    min_force = torch.full((), torch.inf, device=env.device)
    max_force = torch.full((), -torch.inf, device=env.device)
    min_vertical_gap = torch.full((), torch.inf, device=env.device)
    max_vertical_gap = torch.full((), -torch.inf, device=env.device)
    for _ in range(args.steps):
        action = args.action_std * torch.randn(
            (args.num_envs, 4), device=env.device
        )
        obs, reward, terminated, truncated, _ = env.step(action)
        terminated_total += terminated.sum()
        for name in causes:
            causes[name] += getattr(env.task, f"_done_{name}").sum()
        max_r = torch.maximum(max_r, env.task._r_norm.max())
        step_length = env._vehicle.read_state().cable_length
        min_length = torch.minimum(min_length, step_length.min())
        max_length = torch.maximum(max_length, step_length.max())
        min_force = torch.minimum(min_force, env._winch_force.min())
        max_force = torch.maximum(max_force, env._winch_force.max())
        step_state = env._vehicle.read_state()
        vertical_gap = step_state.position[:, 2] - step_state.payload_position[:, 2]
        min_vertical_gap = torch.minimum(min_vertical_gap, vertical_gap.min())
        max_vertical_gap = torch.maximum(max_vertical_gap, vertical_gap.max())
    state = env._vehicle.read_state()
    root_z = env._robot.data.root_pos_w[0, 2]
    body_id = env._robot.find_bodies("body")[0][0]
    rotor_ids = env._robot.find_bodies("rotor.*")[0]
    body_quat = env._robot.data.body_quat_w[0, body_id].tolist()
    rotor_quat = env._robot.data.body_quat_w[0, rotor_ids].tolist()
    joint_state = {
        name: {
            "position": float(env._robot.data.joint_pos[0, i]),
            "velocity": float(env._robot.data.joint_vel[0, i]),
            "default": float(env._robot.data.default_joint_pos[0, i]),
        }
        for i, name in enumerate(env._robot.joint_names)
    }
    body_z = {
        name: float(env._robot.data.body_pos_w[0, i, 2] - root_z)
        for i, name in enumerate(env._robot.body_names)
        if name in {"body", "rod_a", "rod_b", "payload"}
    }
    checks = {
        "observation_finite": bool(torch.isfinite(obs["policy"]).all()),
        "reward_finite": bool(torch.isfinite(reward).all()),
        "cable_length_finite": bool(torch.isfinite(state.cable_length).all()),
        "winch_joint_found": env._vehicle.winch_joint_id >= 0,
        "motor_state_present": env._quad.motor_state is not None,
    }
    ok = all(checks.values())
    verdict = (
        f"[{'OK' if ok else 'FAIL'}] {checks} "
        f"terminated={int(terminated.sum())} truncated={int(truncated.sum())} "
        f"terminated_total={int(terminated_total)} "
        f"causes={{{', '.join(f'{k}: {int(v)}' for k, v in causes.items())}}} "
        f"max_r={float(max_r):.3f} "
        f"length_seen=[{float(min_length):.3f}, {float(max_length):.3f}] "
        f"winch_force=[{float(min_force):.3f}, {float(max_force):.3f}] "
        f"vertical_gap=[{float(min_vertical_gap):.3f}, "
        f"{float(max_vertical_gap):.3f}] "
        f"body_z={body_z} "
        f"body_quat_wxyz={body_quat} rotor_quat_wxyz={rotor_quat} "
        f"rotor_joint_ids={env._vehicle.rotor_joint_ids} "
        f"rotor_targets={env._visual_speed[0].tolist()} "
        f"joint_state={joint_state} "
        f"length=[{state.cable_length.min():.3f}, "
        f"{state.cable_length.max():.3f}]"
    )
    env.close()
except Exception as exc:
    import traceback

    verdict = f"[FAIL] {exc!r}\n{traceback.format_exc()}"

print(verdict, flush=True)
out.write_text(verdict + "\n", encoding="utf-8")
sim_app.close()
