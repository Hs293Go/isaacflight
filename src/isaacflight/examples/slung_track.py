"""[report] Classical slung-payload circle tracking across a wind-condition sweep.

THE PAYLOAD -- not the drone -- tracks an analytic circle (`_trajectory.circle`),
under a batch of wind climates (steady speed x gust level x seeds), on the composed
slung rig (`PayloadCfg`) with PhysX integrating the pendulum. The cascade is the
quasi-static flat-output map of the cable-suspended-load system (Sreenath, Michael &
Kumar, ICRA 2013: the load position is a flat output; the tension direction follows
the load's mass-normalized net acceleration):

    q_hat(t) = (a_ref + g z_hat) / ||a_ref + g z_hat||      # unit cable direction
    x_d(t)   = r_payload_ref(t) + L * q_hat(t)              # nominal drone position
    drone ref = x_d + clamp(Kpp e_p + Kdp e_v, 0.3 L)       # payload-error feedback

fed to the stock `ClassicalControllerBackend` (total mass for the gravity feed-forward
-- the static tension rides through the drone thrust; drone-only inertia for the
attitude loop). Payload state is truth-read (a mocap assumption); the drone flies on
truth too.

HONEST EXPECTATION: the quasi-static map ignores the swing mode (~3.5 rad/s here),
which sits ON TOP of the PD position-loop bandwidth -- gusts ring the pendulum and
the outer loop can excite it. Only the no-wind row is gated (RMS < 0.2 m); the wind
rows are REPORTED as the classical baseline an RL PayloadTrackTask must beat, with
identical metrics.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -m isaacflight.examples.slung_track --headless
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="slung-payload circle tracking report")
parser.add_argument("--seeds", type=int, default=3, help="envs per wind condition")
parser.add_argument("--laps", type=int, default=2)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="/tmp/isaacflight_slung_track.txt")  # noqa: S108
parser.add_argument("--dump", default=None, help="save ref + flown trajectories (npz)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

import os  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaacflight import (  # noqa: E402
    Actuation,
    ClassicalControllerBackend,
    InertialProperties,
    PayloadCfg,
    PinvAllocator,
    WindCfg,
    WindField,
)
from isaacflight.classical_gnc.pid_controller import (  # noqa: E402
    PIDController,
    PIDControllerCfg,
)
from isaacflight.classical_gnc.trajectory import circle  # noqa: E402
from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg  # noqa: E402

_DT = 0.01  # 100 Hz control/physics (the env's sim dt)
_G = 9.81
_RADIUS, _LAP_S, _ALT = 1.5, 8.0, 1.0  # the payload's ring [m, s, m]
_STEADY = (0.0, 3.0, 6.0)  # steady wind speeds, +x [m/s]
_GUST_STD = (0.0, 1.5)  # OU gust levels [m/s] (tau = 1 s)
_KPP, _KDP = 0.5, 0.4  # payload-error -> drone-reference outer PD [m/m]
_KSW = 0.0  # optional swing damping on (v_payload - v_drone)_xy; 0 = off
_CLAMP = 0.3  # outer-loop correction clamp, as a fraction of cable length


class _SlungEnv(LabVectorizedEnv):
    """Task-less slung env: cascade in `_pre_physics_step`, shared wind environment.

    The step hooks run the payload-tracking cascade (truth state -> outer payload PD ->
    `ClassicalControllerBackend` -> force-at-links) against a shared reference; the
    shipped `_environment_forces` supplies wind drag so the craft feels the same
    environment as the stock rotor path. Never terminates -- a ringing env keeps its
    large RMS.
    """

    def arm(
        self, pd: ClassicalControllerBackend, refs, cable_length: float, rec_k: int = 0
    ) -> None:
        """Attach the controller + (payload_ref x3, drone_ref x3) tensors; zero sums."""
        self._pd = pd
        self._r_p, self._v_p, self._a_p, self._x_d, self._v_d, self._a_d = refs
        self._len = cable_length
        self._act = None
        self._steps = 0
        n = self.num_envs
        dev = self.device
        self._err_sq = torch.zeros(n, device=dev)  # payload ||p - r||^2 sums
        self._err_h_sq = torch.zeros(n, device=dev)
        self._err_v_sq = torch.zeros(n, device=dev)
        self._err_max = torch.zeros(n, device=dev)
        self._swing_sum = torch.zeros(n, device=dev)
        self._swing_max = torch.zeros(n, device=dev)
        self._ten_sum = torch.zeros(n, device=dev)
        self._ten_sq = torch.zeros(n, device=dev)
        self._ten_max = torch.zeros(n, device=dev)
        self._min_pz = torch.full((n,), torch.inf, device=dev)
        t = self._r_p.shape[0]
        self._rec_k = rec_k  # record env 0 of each condition for the offline viz
        self._rec_p = torch.zeros(t, rec_k, 3, device=dev) if rec_k else None
        self._rec_d = torch.zeros(t, rec_k, 3, device=dev) if rec_k else None
        self._rec_ids: torch.Tensor | None = None

    def record_envs(self, ids: torch.Tensor) -> None:
        """Choose which envs `--dump` records (one per wind condition)."""
        self._rec_ids = ids

    def _pre_physics_step(self, actions):
        s = self._vehicle.read_state()  # truth: payload mocap assumption
        k = min(self._steps, self._r_p.shape[0] - 1)  # clamp at the last sample
        # Outer loop: payload error -> a clamped drone-reference correction. Never
        # command through the cable: ||delta|| <= _CLAMP * L.
        e_p = self._r_p[k] - s.payload_position
        e_v = self._v_p[k] - s.payload_velocity
        delta = _KPP * e_p + _KDP * e_v
        if _KSW > 0.0:  # optional swing damping (off by default)
            sway = s.payload_velocity - s.linear_velocity
            sway[:, 2] = 0.0
            delta -= _KSW * sway
        norm = delta.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        delta *= (self._len * _CLAMP / norm).clamp(max=1.0)
        self._pd.set_reference(self._x_d[k] + delta, self._v_d[k], self._a_d[k])
        self._pd.update_state(s)
        self._act = self._pd.actuation()
        self._vehicle.commit_step()  # latch v for the next accel finite-diff

        # Metrics: payload tracking error, swing angle, tension (all TRUE state).
        err = s.payload_position - self._r_p[k]
        self._err_sq += err.pow(2).sum(dim=-1)
        self._err_h_sq += err[:, :2].pow(2).sum(dim=-1)
        self._err_v_sq += err[:, 2].pow(2)
        self._err_max = torch.maximum(self._err_max, err.norm(dim=-1))
        cable = s.position - s.payload_position  # payload -> hook (the body origin)
        cosang = (cable[:, 2] / cable.norm(dim=-1).clamp(min=1e-9)).clamp(-1.0, 1.0)
        swing = torch.acos(cosang)
        self._swing_sum += swing
        self._swing_max = torch.maximum(self._swing_max, swing)
        tension = self._vehicle.tension()
        self._ten_sum += tension
        self._ten_sq += tension.pow(2)
        self._ten_max = torch.maximum(self._ten_max, tension)
        self._min_pz = torch.minimum(self._min_pz, s.payload_position[:, 2])
        if self._rec_p is not None and self._rec_ids is not None:
            self._rec_p[self._steps] = s.payload_position[self._rec_ids]
            self._rec_d[self._steps] = s.position[self._rec_ids]
        self._steps += 1

    def _apply_action(self):
        body_force, payload_force = self._environment_forces()
        self._vehicle.apply_actuation(
            Actuation(
                rotor_thrust=self._act.rotor_thrust,
                body_torque=self._act.body_torque,
                body_force=body_force,
                payload_force=payload_force,
            )
        )

    def summary(self) -> dict[str, torch.Tensor]:
        """Per-env metric tensors over the flown trajectory."""
        steps = max(self._steps, 1)
        mean_t = self._ten_sum / steps
        var_t = (self._ten_sq / steps - mean_t.pow(2)).clamp(min=0.0)
        return {
            "rms": (self._err_sq / steps).sqrt(),
            "rms_h": (self._err_h_sq / steps).sqrt(),
            "rms_v": (self._err_v_sq / steps).sqrt(),
            "err_max": self._err_max,
            "swing_mean": self._swing_sum / steps,
            "swing_max": self._swing_max,
            "tension_mean": mean_t,
            "tension_std": var_t.sqrt(),
            "tension_max": self._ten_max,
            "min_payload_z": self._min_pz,
        }

    def _get_dones(self):  # never terminate -> no mid-mission reset
        f = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return f, f

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_observations(self):
        z = torch.zeros((self.num_envs, self.cfg.observation_space), device=self.device)
        return {"policy": z}


def run_track(seeds: int, laps: int, seed: int, rec: bool) -> tuple[dict, dict]:
    """Fly the sweep; return (per-condition table rows, raw arrays for --dump)."""
    rig = PayloadCfg()
    refs = circle(_DT, radius=_RADIUS, lap_s=_LAP_S, alt=_ALT, laps=laps)
    ts, r_p, v_p, a_p = refs.ts, refs.pos, refs.vel, refs.acc
    # Quasi-static flat-output map: tension direction from the load's net accel.
    q = a_p + np.array([0.0, 0.0, _G])
    q_hat = q / np.linalg.norm(q, axis=-1, keepdims=True)
    x_d = r_p + rig.cable_length * q_hat
    v_d = np.gradient(x_d, _DT, axis=0)
    a_d = np.gradient(v_d, _DT, axis=0)

    conds = [(s, g) for g in _GUST_STD for s in _STEADY]  # 6 wind climates
    n = len(conds) * seeds
    cfg = LabVectorizedEnvCfg()  # task_factory=None -> task-less (physics-only) env
    cfg.observation_space = 1  # dummy obs width (task-less; obs is zeroed)
    cfg.scene.num_envs = n
    cfg.spawn_noise = 0.0
    cfg.episode_length_s = 1.0e6  # never truncate; the example owns the trajectory
    cfg.payload = rig
    cfg.robot.init_state.pos = tuple(float(v) for v in x_d[0])
    env = _SlungEnv(cfg)
    dev = env.device

    # Per-env wind climate: condition-major layout, env i -> conds[i // seeds].
    steady = torch.zeros(n, 3, device=dev)
    sigma = torch.zeros(n, device=dev)
    for i in range(n):
        sp, gs = conds[i // seeds]
        steady[i, 0] = sp
        sigma[i] = gs
    gen = torch.Generator(device=dev).manual_seed(seed)
    env._wind = WindField(
        WindCfg(steady=steady, gust_std=sigma, gust_tau=1.0), n, dev, generator=gen
    )

    # Stock PD on the composed craft: TOTAL mass carries the static tension in the
    # gravity feed-forward; the attitude loop keeps the DRONE-only inertia (PhysX).
    rotor_x, rotor_y = env._quad.rotor_offsets
    bid = int(env._robot.find_bodies("body")[0][0])
    inertia_full = env._robot.root_physx_view.get_inertias()[0, bid].reshape(3, 3)
    inertia = torch.diagonal(inertia_full).to(dev).clamp_min(1e-6)
    pd = ClassicalControllerBackend(
        ctrl=PIDController(PinvAllocator(rotor_x, rotor_y), PIDControllerCfg(dt=_DT)),
        inertial=InertialProperties(
            mass=torch.as_tensor(env.total_mass), inertia=inertia
        ),
        position=tuple(float(v) for v in x_d[0]),
    ).to(dev)

    refs = tuple(
        torch.tensor(arr, dtype=torch.float32, device=dev)
        for arr in (r_p, v_p, a_p, x_d, v_d, a_d)
    )
    env.arm(pd, refs, rig.cable_length, rec_k=len(conds) if rec else 0)
    if rec:
        env.record_envs(torch.arange(0, n, seeds, device=dev))  # seed 0 of each cond
    env.reset()
    # Spawn MOVING on the nominal drone path (init_state.lin_vel isn't reliably
    # applied) -- the payload follows through the zeroed cable joints.
    root_vel = torch.zeros(n, 6, device=dev)
    root_vel[:, :3] = refs[4][0]
    env._robot.write_root_velocity_to_sim(root_vel)

    dummy = torch.zeros(n, 4, device=dev)
    for _ in range(ts.shape[0]):
        env.step(dummy)

    per_env = env.summary()
    view = {k: v.view(len(conds), seeds) for k, v in per_env.items()}
    table = {
        "conds": conds,
        "rms": view["rms"].mean(dim=1),
        "rms_h": view["rms_h"].mean(dim=1),
        "rms_v": view["rms_v"].mean(dim=1),
        "err_max": view["err_max"].max(dim=1).values,
        "swing_mean": view["swing_mean"].mean(dim=1),
        "swing_max": view["swing_max"].max(dim=1).values,
        "tension_mean": view["tension_mean"].mean(dim=1),
        "tension_std": view["tension_std"].mean(dim=1),
        "tension_max": view["tension_max"].max(dim=1).values,
        "min_payload_z": view["min_payload_z"].min(dim=1).values,
        "finite": bool(torch.isfinite(per_env["rms"]).all()),
        "touch_z": rig.payload_size / 2.0 + 0.01,  # payload half-height + margin
    }
    raw = {}
    if rec:
        # The shared slung dump schema (scripts/viz_slung.py; docs/visualization.md):
        # geometry for one env per condition + the FULL-BATCH caption metrics.
        payload = env._rec_p.cpu().numpy()  # (T, C, 3) env-local ENU
        raw = {
            "ts": ts,
            "payload": payload,
            "drone": env._rec_d.cpu().numpy(),
            "err": np.linalg.norm(payload - r_p[:, None, :], axis=-1),  # (T, C)
            "conds": np.array(conds),
            "radius": _RADIUS,
            "alt": _ALT,
            "dt": _DT,
            "rms": table["rms"].cpu().numpy(),  # full-batch per-condition mean RMS
            "survival": np.ones(len(conds)),  # the cascade never terminates
            "source": "classical cascade",
        }
    return table, raw


def _main() -> None:
    """Fly the sweep, print + mirror the condition table, exit-code-honest."""
    lines = []
    ok = False
    try:
        table, raw = run_track(args.seeds, args.laps, args.seed, rec=bool(args.dump))
        lines += [
            (
                f"slung circle: R={_RADIUS} m, {_LAP_S} s/lap x{args.laps}, "
                f"payload ring at {_ALT} m ({args.seeds} seeds/cond)"
            ),
            (
                "steady gust |  rms   max   horiz  vert | swing avg/max | "
                "tension avg+/-sd max"
            ),
        ]
        for i, (sp, gs) in enumerate(table["conds"]):
            swing_avg = float(table["swing_mean"][i]) * 57.2958
            swing_mx = float(table["swing_max"][i]) * 57.2958
            lines.append(
                f"{sp:6.1f} {gs:4.1f} | {float(table['rms'][i]):5.3f} "
                f"{float(table['err_max'][i]):5.3f} {float(table['rms_h'][i]):5.3f} "
                f"{float(table['rms_v'][i]):5.3f} | {swing_avg:5.1f} {swing_mx:5.1f} | "
                f"{float(table['tension_mean'][i]):5.2f}+/-"
                f"{float(table['tension_std'][i]):4.2f} "
                f"{float(table['tension_max'][i]):5.2f}"
            )
        no_wind_rms = float(table["rms"][0])
        grounded = float(table["min_payload_z"].min()) < table["touch_z"]
        ok = table["finite"] and not grounded and no_wind_rms < 0.2
        lines.append(
            f"[{'OK' if ok else 'FAIL'}] finite={table['finite']} "
            f"grounded={grounded} no-wind rms={no_wind_rms:.3f} (< 0.2 m gates; "
            "wind rows are the classical baseline for the RL task)"
        )
        if args.dump:
            np.savez(args.dump, **raw)
            lines.append(f"dumped trajectories -> {args.dump}")
    except Exception as e:
        import traceback

        lines += ["[FAIL] " + repr(e), traceback.format_exc()]

    print("\n".join(lines), flush=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    os._exit(0 if ok else 1)  # exit code = verdict; skip Isaac's hanging close()


if __name__ == "__main__":
    _main()
