r"""Boot smoke for the composed slung-payload rig (drone + cable + payload).

De-risks the two undocumented Isaac behaviors the slung design leans on: (1) PhysX
absorbs the runtime-authored spherical-joint chain into the drone articulation (rig
links visible in the batched tensor view), and (2) the rig replicates across cloned
envs under `replicate_physics=True`. Runs the SHIPPED wiring end to end --
`LabVectorizedEnvCfg.payload`/`.wind`, the drone-only mass split, the `State` payload
fields, `tension()`, and `_reset_idx` joint zeroing -- then checks the wind path by
injecting a 5 m/s steady field and watching the payload blow downwind.

If a gate fails, the verdict names the planned fallback: (a) universal joints (two
revolutes + a dummy link) when the spherical DOF layout misbehaves, (b) sibling-scope
authoring or an offline composed USD when absorption/cloning fails.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python scripts/smoke_slung.py --num_envs 64 --headless
"""

import argparse
import os
from pathlib import Path
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="slung-payload rig composition smoke")
parser.add_argument("--num_envs", type=int, default=64)
parser.add_argument("--steps", type=int, default=300)
parser.add_argument("--out", default="/tmp/isaacflight_slung_smoke.txt")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

import torch  # noqa: E402

from isaacflight import Actuation, PayloadCfg, WindCfg, WindField  # noqa: E402
from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg  # noqa: E402

_G = 9.81
_RIG = PayloadCfg()  # the fsc-recipe defaults: 1 m cable, 0.3 kg / 8 cm cube payload


class _SlungSmokeEnv(LabVectorizedEnv):
    """Task-less env: the shipped slung scene, driven by a constant rotor thrust."""

    def set_thrust(self, per_rotor: torch.Tensor) -> None:
        """Fix the per-rotor thrust [N] applied every step (bypasses the motor)."""
        self._thrust = per_rotor

    def _pre_physics_step(self, actions):
        self._vehicle.commit_step()

    def _apply_action(self):
        body_force, payload_force = self._environment_forces()
        self._vehicle.apply_actuation(
            Actuation(
                rotor_thrust=self._thrust,
                body_force=body_force,
                payload_force=payload_force,
            )
        )

    def _get_dones(self):  # never terminate; the smoke owns resets
        f = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return f, f

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_observations(self):
        z = torch.zeros((self.num_envs, self.cfg.observation_space), device=self.device)
        return {"policy": z}


def _hang(env) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-env payload (xy offset, z gap) [m] from the SHIPPED State payload fields."""
    s = env._vehicle.read_state()
    rel = s.payload_position - s.position
    return rel[:, :2].norm(dim=-1), -rel[:, 2]


lines = []
ok = False  # verdict; a crash before the OK/FAIL line leaves this False
try:
    cfg = LabVectorizedEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.observation_space = 1  # task-less: obs is zeroed
    cfg.spawn_noise = 0.0
    cfg.episode_length_s = 1.0e6  # never truncate; the smoke owns resets
    cfg.robot.init_state.pos = (0.0, 0.0, 2.0)  # payload hangs to z = 2 - L = 1 m
    cfg.payload = _RIG  # the shipped composition path (runner._setup_scene)
    cfg.wind = WindCfg()  # all-zeros wind: exercises the cfg wiring neutrally
    env = _SlungSmokeEnv(cfg)
    robot = env._robot
    n, dev = env.num_envs, env.device

    # -- 1) absorption: the rig chain became articulation links + spherical DOFs
    names = list(robot.body_names)
    want_bodies = 5 + _RIG.segments + 1  # body + 4 rotors + cable links + payload
    want_dofs = 3 * (_RIG.segments + 1)  # 3 per passive spherical joint
    lines += [
        f"bodies({robot.num_bodies}): {names}",
        f"dofs({robot.num_joints}): {list(robot.joint_names)}",
    ]
    absorbed = (
        robot.num_bodies == want_bodies
        and "payload" in names
        and all(f"cable_{i}" in names for i in range(_RIG.segments))
    )
    dofs_ok = robot.num_joints == want_dofs

    # -- 2) mass split: drone-only mass feeds the airframe; rig masses surfaced
    rig_mass = _RIG.cable_mass + _RIG.payload_mass
    split = (
        abs(env.total_mass - env.drone_mass - rig_mass) < 1e-4
        and abs(env.payload_mass - _RIG.payload_mass) < 1e-4
    )
    lines.append(
        f"mass: total={env.total_mass:.4f} drone={env.drone_mass:.4f} "
        f"payload={env.payload_mass:.4f} split={split}"
    )

    # -- 3) free hang: exact hover thrust from equilibrium; swing must not grow
    env.reset()
    env.set_thrust(torch.full((n, 4), env.total_mass * _G / 4.0, device=dev))
    dummy = torch.zeros(n, 4, device=dev)
    max_xy = 0.0
    t0 = time.perf_counter()
    for _ in range(args.steps):
        env.step(dummy)
        xy, _zg = _hang(env)
        max_xy = max(max_xy, float(xy.max()))
    rate = args.steps * n / (time.perf_counter() - t0)
    xy, zgap = _hang(env)
    finite = bool(torch.isfinite(robot.data.body_pos_w).all())
    hang = (
        finite
        and float(xy.max()) < 0.05 * _RIG.cable_length
        and float((zgap - _RIG.cable_length).abs().max()) < 0.05 * _RIG.cable_length
        and max_xy < 0.10 * _RIG.cable_length
    )
    lines.append(
        f"hang: xy_max={float(xy.max()):.4f} zgap_err="
        f"{float((zgap - _RIG.cable_length).abs().max()):.4f} "
        f"peak_xy={max_xy:.4f} finite={finite} ({rate:,.0f} steps/s)"
    )

    # -- 4) tether tension via the shipped accessor: ~= m_p * g at the hang
    tension = env._vehicle.tension()
    t_err = float((tension.mean() - env.payload_mass * _G).abs()) / (
        env.payload_mass * _G
    )
    tense = t_err < 0.10
    lines.append(
        f"tension: mean={float(tension.mean()):.3f} N vs m*g="
        f"{env.payload_mass * _G:.3f} N (err {t_err * 100:.1f}%)"
    )

    # -- 5) reset hygiene THROUGH the shipped _reset_idx: swing it up, env.reset()
    jdim = (n, robot.num_joints)
    robot.write_joint_state_to_sim(
        torch.zeros(jdim, device=dev), 4.0 * (torch.rand(jdim, device=dev) - 0.5)
    )
    for _ in range(50):
        env.step(dummy)
    swung_xy, _ = _hang(env)
    swung = float(swung_xy.max()) > 0.05  # the perturbation visibly took
    env.reset()  # the runner zeroes the cable DOFs + respawns the root
    for _ in range(30):
        env.step(dummy)
    xy, _ = _hang(env)
    jpos_max = float(robot.data.joint_pos.abs().max())
    calm = float(xy.max()) < 0.05 * _RIG.cable_length and jpos_max < 0.1
    lines.append(
        f"reset: swung={swung} (peak {float(swung_xy.max()):.3f}) -> "
        f"xy_max={float(xy.max()):.4f} jpos_max={jpos_max:.4f}"
    )

    # -- 6) clone independence: the far env's payload hangs under ITS drone
    e = n - 1
    pid = robot.find_bodies("payload")[0][0]
    d = robot.data
    far_xy = float((d.body_pos_w[e, pid, :2] - d.root_pos_w[e, :2]).norm())
    far_org = float((d.body_pos_w[e, pid, :2] - env.scene.env_origins[e, :2]).norm())
    cloned = far_xy < 0.05 * _RIG.cable_length and far_org < 1.0
    lines.append(f"clone(env {e}): xy={far_xy:.4f} |payload-origin|={far_org:.3f}")

    # -- 7) wind response: a 5 m/s +x field blows the hanging payload downwind.
    # The free-flying system accelerates downwind, so the quasi-static offset is
    # (1 - m_p/M) * F_drag / (m_p * g) * L ~ 2 cm, oscillating undamped around it --
    # time-average the whole window and gate well below the mean, above the noise.
    env._wind = WindField(WindCfg(steady=(5.0, 0.0, 0.0)), n, dev)
    x_off = torch.zeros(n, device=dev)
    y_off = torch.zeros(n, device=dev)
    for _ in range(200):
        env.step(dummy)
        s = env._vehicle.read_state()
        rel = s.payload_position - s.position
        x_off += rel[:, 0] / 200.0
        y_off += rel[:, 1] / 200.0
    windy = (
        float(x_off.mean()) > 0.008  # payload hangs visibly downwind (+x)
        and float(y_off.abs().mean()) < 0.01
        and bool(torch.isfinite(robot.data.body_pos_w).all())
    )
    lines.append(
        f"wind(5 m/s +x): x_off={float(x_off.mean()):.4f} "
        f"y_off={float(y_off.abs().mean()):.4f}"
    )

    ok = (
        absorbed
        and dofs_ok
        and split
        and hang
        and tense
        and swung
        and calm
        and cloned
        and windy
    )
    lines.append(
        f"[{'OK' if ok else 'FAIL'}] absorbed={absorbed} dofs={dofs_ok} split={split} "
        f"hang={hang} tension={tense} reset={swung and calm} clone={cloned} "
        f"wind={windy}"
    )
    if not absorbed or not cloned:
        lines.append("hint: fallback (b) -- sibling-scope rig / offline composed USD")
    if not dofs_ok:
        lines.append("hint: fallback (a) -- universal joints (2x revolute + dummy)")
    env.close()
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)  # console verdict (flushed stdout reaches carb)
Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
os._exit(0 if ok else 1)  # exit code = verdict; skip Isaac's hanging close()
