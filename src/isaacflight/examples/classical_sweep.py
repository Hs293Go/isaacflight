"""GPU-parallel classical gain sweep on classical_nav's saddle TRACKING objective.

The classical counterpart to the RL race workflow -- and the payoff of the batch-aware
ESKF. N drones on Isaac's GPU-parallel articulation plant (PhysX integrates the dynamics
force-at-links -- no analytic plant, per CLAUDE.md), each tracking the SAME min-snap
saddle circuit (`_trajectory` -- exactly what `classical_nav` flies) with a DIFFERENT
(ESKF, PD) gain vector. Scored by the standard min-snap TRACKING error -- position-error
RMS over the whole trajectory (Mellinger & Kumar 2011; Lee et al. 2010) -- so the argmin
HUGS the maneuver tightest and transfers straight to classical_nav.

Four knobs per env: the ESKF's position-meas std (R inflation) and accel process-noise
density + scale factors on the PD position (kp) and velocity (kv) gains. The velocity /
acceleration / body-rate feed-forward is set from the reference each step (shared r(t);
only the gains differ).

Headless-only: this is an OPTIMIZER, and a windowed viewport cannot render N drones per
step (it hangs) -- watch classical control in `classical_nav` instead.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -m isaacflight.examples.classical_sweep --n_envs 4096
"""

from __future__ import annotations

import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="GPU-parallel classical gain sweep")
parser.add_argument("--n_envs", type=int, default=4096)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="/tmp/isaacflight_classical_sweep.txt")  # noqa: S108
parser.add_argument(
    "--dump", default=None, help="save gains + scores + a few flown envs"
)
parser.add_argument("--rec_k", type=int, default=16, help="envs to record for the GIF")
parser.add_argument("--showcase", action="store_true", help="tight gain band (GIF)")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
# Headless-only optimizer: a windowed run renders every drone every step (DirectRLEnv
# renders whenever has_gui()), infeasible for N in the thousands -- it hangs. Force it.
args.headless = True

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

import os  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from isaacflight.classical_gnc.control import ClassicalControllerBackend  # noqa: E402
from isaacflight.classical_gnc.controller import InertialProperties  # noqa: E402
from isaacflight.classical_gnc.eskf import Eskf, EskfConfig  # noqa: E402
from isaacflight.classical_gnc.pid_controller import (  # noqa: E402
    PIDController,
    PIDControllerCfg,
)
from isaacflight.classical_gnc.pinv_allocator import PinvAllocator  # noqa: E402
from isaacflight.classical_gnc.trajectory import saddle  # noqa: E402
from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg  # noqa: E402
from isaacflight.mavlink.geo_mag import field_ned_gauss  # noqa: E402
from isaacflight.sensors import (  # noqa: E402
    Imu,
    ImuNoiseConfig,
    LocalPosition,
    LocalPositionNoiseConfig,
    Magnetometer,
    MagnetometerNoiseConfig,
)

_DT = 0.01  # 100 Hz control/physics (the env's sim dt)
_MAG_HZ = 50.0  # compass rate; GPS corrects every step (R inflated)
_HOME_LAT, _HOME_LON = 47.4, 8.5  # deg -- WMM field for the compass heading
_BASE_KP = (0.8, 0.8, 2.0)  # PD gains the per-env scale multiplies
_BASE_KV = (1.5, 1.5, 3.0)


class _SweepEnv(LabVectorizedEnv):
    """`LabVectorizedEnv` tracking one shared saddle per env, one gain vector each.

    PhysX stays the plant. The step hooks run the classical stack (sensors -> ESKF -> PD
    WITH velocity/accel feed-forward -> force-at-links) tracking a shared min-snap
    reference r(t); the score is each env's position-error RMS -- how tightly its gains
    HUG the trajectory. It never terminates -- a bad-gain drone keeps its large RMS.
    """

    def arm(self, imu, gps, mag, pd, eskf_cfg, ref, rec_k=0) -> None:
        """Attach the batched stack + the shared reference; init the RMS accumulator."""
        self._imu, self._gps, self._mag, self._pd = imu, gps, mag, pd
        self._eskf_cfg = eskf_cfg
        self._eskf: Eskf | None = None
        self._act = None
        # each element (T, 3) on device: pos, vel, accel, body-rate feed-forward
        self._ref_pos, self._ref_vel, self._ref_acc, self._ref_omega = ref
        n = self.num_envs
        self._err_sq = torch.zeros(n, device=self.device)  # sum ||p - r||^2 -> RMS
        self._steps = 0
        self._rec_k = rec_k  # record the first rec_k envs' true positions for the GIF
        t = self._ref_pos.shape[0]
        self._rec = torch.zeros(t, rec_k, 3, device=self.device) if rec_k else None

    def _pre_physics_step(self, actions):
        dt = self.cfg.sim.dt
        true = self._vehicle.read_state()
        eskf = self._eskf
        if eskf is None:  # init the filter from the (known) spawn pose
            eskf = Eskf(
                position=true.position,
                attitude=true.attitude,
                velocity=true.linear_velocity,  # spawn MOVING (closed circuit)
                device=self.device,
                config=self._eskf_cfg,
            )
            self._eskf = eskf
        k = min(self._steps, self._ref_pos.shape[0] - 1)  # clamp at the last sample
        # all envs track the SAME reference r(t) -- shared setpoint + feed-forward
        self._pd.set_reference(
            self._ref_pos[k], self._ref_vel[k], self._ref_acc[k], self._ref_omega[k]
        )
        imu_m = self._imu.update(true, dt)
        eskf.predict(imu_m.accel, imu_m.gyro, dt)
        gps_m = self._gps.update(true, dt)
        if gps_m is not None:
            eskf.update_position(gps_m.position)
        mag_m = self._mag.update(true, dt)
        if mag_m is not None:
            eskf.update_mag(mag_m.field, self._mag.field_enu)
        self._pd.update_state(eskf.state())
        self._act = self._pd.actuation()
        self._vehicle.commit_step()  # latch v for the next accel finite-diff

        # Accumulate the TRUE tracking error (the min-snap hug), per env.
        self._err_sq += (true.position - self._ref_pos[k]).pow(2).sum(dim=-1)  # (N,)
        if self._rec is not None:
            self._rec[self._steps] = true.position[: self._rec_k]
        self._steps += 1

    def scores(self):
        """Per-env position-error RMS over the trajectory [m]. Lower = better."""
        return torch.sqrt(self._err_sq / max(self._steps, 1))

    def _apply_action(self):
        self._vehicle.apply_actuation(self._act)

    def _get_dones(self):  # never terminate -> no mid-mission reset
        f = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return f, f

    def _get_rewards(self):
        return torch.zeros(self.num_envs, device=self.device)

    def _get_observations(self):
        z = torch.zeros((self.num_envs, self.cfg.observation_space), device=self.device)
        return {"policy": z}


def _loguniform(lo, hi, n, gen, dev):
    """N samples log-uniform in [lo, hi] (for the scale-free noise/std knobs)."""
    return lo * (hi / lo) ** torch.rand(n, generator=gen, device=dev)


def run_sweep(
    n_envs: int = 4096, seed: int = 0, rec_k: int = 0, showcase: bool = False
) -> dict:
    """Sweep N (ESKF, PD) gains tracking the saddle; return RMS scores + argmin."""
    refs = saddle(_DT)  # the shared min-snap saddle circuit (numpy)
    ts, pos, vel, acc, omega = refs.ts, refs.pos, refs.vel, refs.acc, refs.body_rates
    r0, v0 = pos[0], vel[0]
    cfg = LabVectorizedEnvCfg()  # task_factory=None -> task-less (physics-only) env
    cfg.observation_space = 1  # dummy obs width (task-less; obs is zeroed)
    cfg.scene.num_envs = n_envs
    cfg.spawn_noise = 0.0  # clean shared spawn -> a fair gain comparison
    cfg.robot.init_state.pos = (float(r0[0]), float(r0[1]), float(r0[2]))  # on r(0)
    cfg.robot.init_state.lin_vel = (float(v0[0]), float(v0[1]), float(v0[2]))  # MOVING
    cfg.episode_length_s = 1.0e6  # never truncate; the sweep owns the trajectory
    env = _SweepEnv(cfg)
    dev = env.device
    ref = (
        torch.tensor(pos, dtype=torch.float32, device=dev),
        torch.tensor(vel, dtype=torch.float32, device=dev),
        torch.tensor(acc, dtype=torch.float32, device=dev),
        torch.tensor(omega, dtype=torch.float32, device=dev),
    )
    total_steps = ref[0].shape[0]
    gen = torch.Generator(device=dev).manual_seed(seed)

    # Airframe geometry for the PD, straight from the built articulation (mass + inertia
    # from PhysX, rotor offsets from the airframe) -- no fabricated numbers.
    rotor_x, rotor_y = env._quad.rotor_offsets
    mass = float(env._robot.root_physx_view.get_masses().sum(dim=-1)[0])
    bid = int(env._robot.find_bodies("body")[0][0])
    inertia_full = env._robot.root_physx_view.get_inertias()[0, bid].reshape(3, 3)
    inertia = torch.diagonal(inertia_full).to(dev).clamp_min(1e-6)

    # Per-env gains: log-uniform for the scale-free stds, uniform for the gain scales.
    # `showcase` narrows the band around the optimum so every recorded drone tracks the
    # (hard) saddle well -- a clean GIF, not an optimizer's wide exploration.
    ps_lo, ps_hi = (0.03, 0.10) if showcase else (0.02, 0.5)
    an_lo, an_hi = (0.8, 2.0) if showcase else (0.05, 2.0)
    k_lo, k_span = (2.5, 2.0) if showcase else (0.3, 4.7)
    pos_std = _loguniform(ps_lo, ps_hi, n_envs, gen, dev)
    accel_nd = _loguniform(an_lo, an_hi, n_envs, gen, dev)
    kp_scale = k_lo + k_span * torch.rand(n_envs, generator=gen, device=dev)
    kv_scale = k_lo + k_span * torch.rand(n_envs, generator=gen, device=dev)
    kp_env = torch.tensor(_BASE_KP, device=dev) * kp_scale[:, None]
    kv_env = torch.tensor(_BASE_KV, device=dev) * kv_scale[:, None]

    # Classical stack (classical_nav recipe, batched): calibrated IMU, low-noise GPS at
    # step, a 50 Hz compass for yaw. FIXED true noise; the swept knobs are the ESKF's
    # belief (EskfConfig) and the PD position/velocity gains.
    imu = Imu(
        n_envs,
        dev,
        noise=ImuNoiseConfig(accel_turn_on_bias_sigma=0.0, gyro_turn_on_bias_sigma=0.0),
        generator=gen,
    )
    gps = LocalPosition(
        n_envs,
        dev,
        noise=LocalPositionNoiseConfig(pos_std=(0.02, 0.02, 0.02)),
        generator=gen,
    )
    bn, be, bd = field_ned_gauss(_HOME_LAT, _HOME_LON)
    mag = Magnetometer(
        n_envs,
        dev,
        update_rate=_MAG_HZ,
        field_enu=(be, bn, -bd),
        noise=MagnetometerNoiseConfig(),
        generator=gen,
    )
    sweep_cfg = PIDControllerCfg(
        kp=kp_env,  # (N, 3) per-env gain vectors -- THE sweep knob
        kv=kv_env,
        ki=(0.1, 0.1, 0.1),
        kr=(40.0, 40.0, 20.0),
        kw=(8.0, 8.0, 4.0),
        tilt_limit=False,  # the saddle's feed-forward needs up to ~28 deg tilt
        dt=_DT,
    )
    pd = ClassicalControllerBackend(
        ctrl=PIDController(PinvAllocator(rotor_x, rotor_y), sweep_cfg),
        inertial=InertialProperties(mass=torch.as_tensor(mass), inertia=inertia),
        position=(float(r0[0]), float(r0[1]), float(r0[2])),
    ).to(dev)
    env.arm(
        imu,
        gps,
        mag,
        pd,
        EskfConfig(position_meas_std=pos_std, accel_noise_density=accel_nd),
        ref,
        rec_k=rec_k,
    )
    env.reset()
    # spawn MOVING (init_state.lin_vel isn't reliably applied) -- write r'(0) per env
    root_vel = torch.zeros(n_envs, 6, device=dev)
    root_vel[:, :3] = torch.tensor(v0, device=dev)
    env._robot.write_root_velocity_to_sim(root_vel)

    dummy = torch.zeros(n_envs, 4, device=dev)
    for _ in range(total_steps):
        env.step(dummy)

    rms = env.scores()
    inf = torch.full_like(rms, float("inf"))
    rms = torch.where(torch.isfinite(rms), rms, inf)
    out = {
        "pos_meas_std": pos_std,
        "accel_noise_density": accel_nd,
        "kp_scale": kp_scale,
        "kv_scale": kv_scale,
        "rms": rms,
        "best": int(rms.argmin()),
    }
    if rec_k:  # a handful of flown envs + the reference, for the GIF
        out["rec"] = env._rec.cpu().numpy()  # (T, rec_k, 3)
        out["rec_rms"] = rms[:rec_k].cpu().numpy()
        out["ref"] = pos
        out["ts"] = ts
    return out


def _main() -> None:
    """Run the sweep, print + mirror the winning tuning to a file, exit-code-honest."""
    lines = []
    ok = False
    try:
        r = run_sweep(
            args.n_envs,
            args.seed,
            rec_k=args.rec_k if args.dump else 0,
            showcase=args.showcase,
        )
        b = r["best"]
        kps, kvs = float(r["kp_scale"][b]), float(r["kv_scale"][b])
        kp = tuple(round(k * kps, 3) for k in _BASE_KP)
        kv = tuple(round(k * kvs, 3) for k in _BASE_KV)
        best_rms = float(r["rms"][b])
        med_rms = float(r["rms"].median())
        lines += [
            f"swept {args.n_envs} gains tracking the saddle (min-snap RMS objective)",
            f"best RMS {best_rms * 100:.1f} cm (median {med_rms * 100:.1f} cm)",
            (
                f"best pos_meas_std={float(r['pos_meas_std'][b]):.3f} "
                f"accel_noise_density={float(r['accel_noise_density'][b]):.3f}"
            ),
            f"best kp_scale={kps:.3f} kv_scale={kvs:.3f}",
            f"best PD gains: kp={kp} kv={kv}",
        ]
        ok = best_rms < 0.5  # sane: the best tuning hugs the maneuver within 50 cm
        if args.dump:  # per-env gains + scores (+ a few flown envs) for the offline viz
            import numpy as np

            arrs = {
                k: (v.cpu().numpy() if hasattr(v, "cpu") else v)
                for k, v in r.items()
                if k != "best"
            }
            np.savez(args.dump, **arrs)
            lines.append(f"dumped {args.n_envs} results -> {args.dump}")
    except Exception as e:
        import traceback

        lines += ["[FAIL] " + repr(e), traceback.format_exc()]

    print("\n".join(lines), flush=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
    os._exit(0 if ok else 1)  # exit code = verdict; skip Isaac's hanging close()


if __name__ == "__main__":
    _main()
