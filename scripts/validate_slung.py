r"""Physics validation for the composed slung rig -- analytic ground truths.

Four checks against closed-form mechanics (allowed here: this is verification, not a
shipped plant), one boot:

1. PENDULUM PERIOD -- free hover (the as-flown boundary condition; a kinematically
   re-pinned root is NOT fixed within a physics step and only injects pivot noise),
   cable kicked ~10 deg: the payload must swing at the free-support period
   T = 2*pi*sqrt(L/g * M_drone/M_total) (support recoil raises the frequency;
   masses read live from PhysX), with no secular amplitude growth over ~10 periods
   (solver energy sanity at dt = 0.01). Cable-mass distribution + 10-deg large-angle
   corrections are sub-1%, inside the 5% gate.
2. HOVER TENSION -- free hang under exact hover thrust: tether tension = m_p * g.
3. PD HOVER THRUST -- the stock ClassicalControllerBackend holding the composed craft
   commands a mean total thrust of (m_drone + m_cable + m_payload) * g (mass-split end
   to end).
4. WIND-OFF PARITY -- an all-zeros WindCfg and wind=None produce the SAME kicked
   trajectory (the wind path injects nothing when disabled).

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python scripts/validate_slung.py --headless
"""

import argparse
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="slung-payload physics validation")
parser.add_argument("--num_envs", type=int, default=4)
parser.add_argument("--out", default="/tmp/isaacflight_slung_validate.txt")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

import math  # noqa: E402

import torch  # noqa: E402

from isaacflight import (  # noqa: E402
    Actuation,
    ClassicalControllerBackend,
    InertialProperties,
    PayloadCfg,
    PIDController,
    PIDControllerCfg,
    PinvAllocator,
    WindCfg,
)
from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg  # noqa: E402

_G = 9.81
_DT = 0.01
_RIG = PayloadCfg()
_SPAWN = (0.0, 0.0, 2.0)


class _ValidateEnv(LabVectorizedEnv):
    """Task-less env: constant-thrust or PD control, with an optional pinned root."""

    def arm(
        self,
        thrust: torch.Tensor | None = None,
        pd: ClassicalControllerBackend | None = None,
    ):
        """Drive with a fixed per-rotor thrust [N] or the PD controller."""
        self._thrust, self._pd, self._act = thrust, pd, None

    def _pre_physics_step(self, actions):
        if self._pd is not None:
            self._pd.update_state(self._vehicle.read_state())
            self._act = self._pd.actuation()
        self._vehicle.commit_step()

    def _apply_action(self):
        body_force, payload_force = self._environment_forces()
        act = self._act
        self._vehicle.apply_actuation(
            Actuation(
                rotor_thrust=act.rotor_thrust if act is not None else self._thrust,
                body_torque=act.body_torque if act is not None else None,
                body_force=body_force,
                payload_force=payload_force,
            )
        )

    def _get_dones(self):  # never terminate; the checks own resets
        f = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return f, f

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_observations(self):
        z = torch.zeros((self.num_envs, self.cfg.observation_space), device=self.device)
        return {"policy": z}


def _kick(env, rate: float = 0.35) -> None:
    """Spin the hook joint's first two DOFs at `rate` rad/s (~10 deg swing).

    The two horizontal-axis rotations swing the payload; the cable-axis twist (a
    free spin with no restoring force) is left alone.
    """
    robot = env._robot
    hook = robot.find_joints("joint_hook:.*")[0][:2]
    vel = torch.zeros(env.num_envs, robot.num_joints, device=env.device)
    vel[:, hook] = rate
    robot.write_joint_state_to_sim(torch.zeros_like(vel), vel)


def _payload_rel_x(env) -> torch.Tensor:
    """(N,) payload x offset from the drone (the swing coordinate)."""
    s = env._vehicle.read_state()
    return s.payload_position[:, 0] - s.position[:, 0]


lines = []
ok = False
try:
    cfg = LabVectorizedEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.observation_space = 1
    cfg.spawn_noise = 0.0
    cfg.episode_length_s = 1.0e6
    cfg.robot.init_state.pos = _SPAWN
    cfg.payload = _RIG
    cfg.wind = WindCfg()  # all-zeros: the parity check flips it against None
    env = _ValidateEnv(cfg)
    n, dev = env.num_envs, env.device
    dummy = torch.zeros(n, 4, device=dev)
    hover = torch.full((n, 4), env.total_mass * _G / 4.0, device=dev)

    # -- 1) pendulum period + energy sanity, free hover (the as-flown boundary
    # condition -- the drone recoils, so the swing runs at the free-support
    # frequency; a per-step kinematic re-pin cannot fix the pivot WITHIN a physics
    # step and only injects 100 Hz pivot noise).
    env.arm(thrust=hover)
    env.reset()
    _kick(env)
    steps = 2000  # ~13 periods at T ~ 1.5 s
    xs = torch.zeros(steps)
    for k in range(steps):
        env.step(dummy)
        xs[k] = _payload_rel_x(env)[0]
    x = (xs - xs.mean()).numpy()
    crossings = ((x[:-1] * x[1:]) < 0).nonzero()[0]
    # Free-support pendulum: the pivot mass M_d recoils -> omega^2 = g/L * M/M_d.
    t_ref = (
        2.0
        * math.pi
        * math.sqrt(_RIG.cable_length / _G * env.drone_mass / env.total_mass)
    )
    t_meas = 2.0 * float(crossings[-1] - crossings[0]) * _DT / (len(crossings) - 1)
    period_err = abs(t_meas - t_ref) / t_ref
    amp0 = float(abs(x[:400]).max())  # first ~2.5 periods
    amp1 = float(abs(x[-400:]).max())  # last ~2.5 periods
    period_ok = period_err < 0.05 and len(crossings) >= 10  # ~2/period
    energy_ok = amp1 < 1.1 * amp0
    lines.append(
        f"pendulum: T={t_meas:.4f} s vs free-support 2pi*sqrt(L/g*Md/M)="
        f"{t_ref:.4f} s (err {period_err * 100:.2f}%), amp {amp0:.3f} -> "
        f"{amp1:.3f} m ({len(crossings)} crossings)"
    )

    # -- 2) hover tension (free hang, exact hover thrust)
    env.arm(thrust=hover)
    env.reset()
    for _ in range(200):
        env.step(dummy)
    tension = float(env._vehicle.tension().mean())
    want_t = env.payload_mass * _G
    tension_ok = abs(tension - want_t) / want_t < 0.02
    lines.append(f"tension: {tension:.4f} N vs m_p*g={want_t:.4f} N")

    # -- 3) PD hover: mean commanded total thrust = (m_d + m_c + m_p) * g
    rotor_x, rotor_y = env._quad.rotor_offsets
    bid = int(env._robot.find_bodies("body")[0][0])
    inertia = torch.diagonal(
        env._robot.root_physx_view.get_inertias()[0, bid].reshape(3, 3)
    ).to(dev)
    pd = ClassicalControllerBackend(
        ctrl=PIDController(PinvAllocator(rotor_x, rotor_y), PIDControllerCfg(dt=_DT)),
        inertial=InertialProperties(
            mass=torch.as_tensor(env.total_mass), inertia=inertia
        ),
        position=_SPAWN,
    ).to(dev)
    env.arm(pd=pd)
    env.reset()
    total_cmd = 0.0
    for k in range(400):
        env.step(dummy)
        if k >= 200:  # settled half
            total_cmd += float(env._act.rotor_thrust.sum(dim=-1).mean()) / 200.0
    want_w = env.total_mass * _G
    thrust_ok = abs(total_cmd - want_w) / want_w < 0.02
    lines.append(f"pd hover: mean thrust {total_cmd:.4f} N vs W={want_w:.4f} N")

    # -- 4) wind-off parity: zero WindCfg vs wind=None, same kicked trajectory
    def _kicked_run() -> torch.Tensor:
        env.arm(thrust=hover)
        env.reset()
        _kick(env)
        rec = torch.zeros(500, 3, device=dev)
        for k in range(500):
            env.step(dummy)
            rec[k] = env._vehicle.read_state().payload_position[0]
        return rec

    rec_zero = _kicked_run()  # cfg-built all-zeros WindField
    env._wind = None
    rec_none = _kicked_run()
    par_diff = float((rec_zero - rec_none).abs().max())
    parity_ok = par_diff < 1e-4
    lines.append(f"wind-off parity: max |dx| = {par_diff:.2e} m over 500 steps")

    ok = period_ok and energy_ok and tension_ok and thrust_ok and parity_ok
    lines.append(
        f"[{'OK' if ok else 'FAIL'}] period={period_ok} energy={energy_ok} "
        f"tension={tension_ok} pd_thrust={thrust_ok} parity={parity_ok}"
    )
    env.close()
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)
Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
os._exit(0 if ok else 1)  # exit code = verdict; skip Isaac's hanging close()
