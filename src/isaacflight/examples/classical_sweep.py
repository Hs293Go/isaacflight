"""GPU-parallel classical gain sweep that optimizes classical_nav's OWN mission.

The classical counterpart to the RL race workflow -- and the payoff of the batch-aware
ESKF. N drones on Isaac's GPU-parallel articulation plant (PhysX integrates the dynamics
force-at-links -- no analytic plant, per CLAUDE.md), each flying `classical_nav`'s EXACT
mission with a DIFFERENT (ESKF, PD) gain vector: the same 5 m-leg waypoints, the same
below-spawn, and the event-driven succession (advance when the TRUE position dwells
in a waypoint's region). Scored by classical_nav's own objective -- waypoints
reached (primary), mean tracking error (tiebreak) -- so the argmin is a tuning that
TRANSFERS to classical_nav rather than one that overfits a proxy schedule.

Four knobs are swept per env: the ESKF's position-measurement std (R inflation) and
accel process-noise density, and scale factors on the PD position (kp) and velocity
(kv) gains.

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
parser.add_argument("--total_steps", type=int, default=3000, help="mission steps")
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default="/tmp/isaacflight_classical_sweep.txt")  # noqa: S108
parser.add_argument("--dump", default=None, help="save gains + scores to an .npz")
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

from isaacflight.control import PDController  # noqa: E402
from isaacflight.eskf import Eskf, EskfConfig  # noqa: E402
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
_BASE_KP = (0.8, 0.8, 2.0)  # classical_nav's gentle PD gains (scaled per env)
_BASE_KV = (1.5, 1.5, 3.0)
# classical_nav's exact mission: climb, a 5 m square, descend -- spawned BELOW wp0.
_SPAWN_Z = 1.0
_WAYPOINTS = (
    (0.0, 0.0, 1.5),
    (5.0, 0.0, 1.5),
    (5.0, 5.0, 1.5),
    (0.0, 0.0, 1.5),
    (0.0, 0.0, 1.0),
)
_ATTRACT_RADIUS = 0.2  # [m] region of attraction (classical_nav)
_DWELL_STEPS = 100  # hold the region this long before advancing (classical_nav)


class _SweepEnv(LabVectorizedEnv):
    """`LabVectorizedEnv` flying classical_nav's mission per env, one gain vector each.

    PhysX stays the plant. The step hooks run the classical stack (sensors -> ESKF -> PD
    -> force-at-links) toward each env's CURRENT waypoint, advancing it once the TRUE
    position dwells in the region of attraction (classical_nav's honest, event-driven
    succession). It never terminates -- a bad-gain drone keeps its bad score (few
    waypoints reached) rather than being reset.
    """

    def arm(self, imu, gps, mag, pd, eskf_cfg, waypoints) -> None:
        """Attach the batched classical stack + init the per-env succession state."""
        self._imu, self._gps, self._mag, self._pd = imu, gps, mag, pd
        self._eskf_cfg = eskf_cfg
        self._eskf: Eskf | None = None
        self._act = None
        self._wp = torch.tensor(waypoints, dtype=torch.float32, device=self.device)
        n = self.num_envs
        self._wp_idx = torch.zeros(n, dtype=torch.long, device=self.device)
        self._dwell = torch.zeros(n, dtype=torch.long, device=self.device)
        self._sum_dist = torch.zeros(n, device=self.device)
        self._steps = 0

    def _pre_physics_step(self, actions):
        dt = self.cfg.sim.dt
        true = self._vehicle.read_state()
        eskf = self._eskf
        if eskf is None:  # init the filter from the (known) spawn pose
            eskf = Eskf(
                position=true.position,
                attitude=true.attitude,
                device=self.device,
                config=self._eskf_cfg,
            )
            self._eskf = eskf
        cur = self._wp[self._wp_idx.clamp(max=self._wp.shape[0] - 1)]  # (N, 3) target
        self._pd._sp_pos = cur  # per-env setpoint (each env chases its own waypoint)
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

        # Event-driven succession on the TRUE position (classical_nav's honest check):
        # advance an env's waypoint once it has dwelt in the region of attraction.
        dist = torch.linalg.norm(true.position - cur, dim=-1)  # (N,)
        self._sum_dist += dist
        self._steps += 1
        within = dist < _ATTRACT_RADIUS
        zero = torch.zeros_like(self._dwell)
        self._dwell = torch.where(within, self._dwell + 1, zero)
        advance = (self._dwell >= _DWELL_STEPS) & (self._wp_idx < self._wp.shape[0])
        self._wp_idx = torch.where(advance, self._wp_idx + 1, self._wp_idx)
        self._dwell = torch.where(advance, zero, self._dwell)

    def scores(self):
        """Per-env (reached, score): classical_nav's objective. Lower score = better."""
        reached = self._wp_idx.float()  # 0..W waypoints reached
        mean_dist = self._sum_dist / max(self._steps, 1)
        w = float(self._wp.shape[0])
        # (W - reached) dominates (each missed waypoint costs 1); tracking breaks ties.
        score = (w - reached) + torch.tanh(mean_dist / 2.0)
        return reached, score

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


def run_sweep(n_envs: int = 4096, total_steps: int = 3000, seed: int = 0) -> dict:
    """Sweep N (ESKF, PD) gains over classical_nav's mission; return scores + argmin."""
    cfg = LabVectorizedEnvCfg()  # task_factory=None -> task-less (physics-only) env
    cfg.observation_space = 1  # dummy obs width (task-less; obs is zeroed)
    cfg.scene.num_envs = n_envs
    cfg.spawn_noise = 0.0  # clean shared spawn -> a fair gain comparison
    cfg.robot.init_state.pos = (0.0, 0.0, _SPAWN_Z)  # spawn below wp0 (classical_nav)
    cfg.episode_length_s = 1.0e6  # never truncate; the sweep owns the mission
    env = _SweepEnv(cfg)
    dev = env.device
    gen = torch.Generator(device=dev).manual_seed(seed)

    # Airframe geometry for the PD, straight from the built articulation (mass + inertia
    # from PhysX, rotor offsets from the airframe) -- no fabricated numbers.
    rotor_x, rotor_y = env._quad.rotor_offsets
    mass = float(env._robot.root_physx_view.get_masses().sum(dim=-1)[0])
    bid = int(env._robot.find_bodies("body")[0][0])
    inertia_full = env._robot.root_physx_view.get_inertias()[0, bid].reshape(3, 3)
    inertia = torch.diagonal(inertia_full).to(dev).clamp_min(1e-6)

    # Per-env gains: log-uniform for the scale-free stds, uniform for the gain scales.
    pos_std = _loguniform(0.02, 0.5, n_envs, gen, dev)
    accel_nd = _loguniform(0.05, 2.0, n_envs, gen, dev)
    kp_scale = 0.3 + 2.7 * torch.rand(n_envs, generator=gen, device=dev)
    kv_scale = 0.3 + 2.7 * torch.rand(n_envs, generator=gen, device=dev)
    kp_env = torch.tensor(_BASE_KP, device=dev) * kp_scale[:, None]
    kv_env = torch.tensor(_BASE_KV, device=dev) * kv_scale[:, None]

    # Classical stack (classical_nav recipe, batched): calibrated IMU, low-noise GPS
    # every step, a 50 Hz compass for yaw. FIXED true noise; the swept knobs are the
    # ESKF's belief (EskfConfig) and the PD position/velocity gains.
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
    pd = PDController(
        rotor_x=rotor_x,
        rotor_y=rotor_y,
        mass=mass,
        dt=_DT,
        inertia=inertia,
        position=_WAYPOINTS[0],
        kp=kp_env,
        kv=kv_env,
        ki=(0.1, 0.1, 0.1),
        kr=(40.0, 40.0, 20.0),
        kw=(8.0, 8.0, 4.0),
    ).to(dev)
    env.arm(
        imu,
        gps,
        mag,
        pd,
        EskfConfig(position_meas_std=pos_std, accel_noise_density=accel_nd),
        _WAYPOINTS,
    )
    env.reset()

    dummy = torch.zeros(n_envs, 4, device=dev)
    for _ in range(total_steps):
        env.step(dummy)

    reached, score = env.scores()
    inf = torch.full_like(score, float("inf"))
    score = torch.where(torch.isfinite(score), score, inf)
    return {
        "pos_meas_std": pos_std,
        "accel_noise_density": accel_nd,
        "kp_scale": kp_scale,
        "kv_scale": kv_scale,
        "reached": reached,
        "score": score,
        "best": int(score.argmin()),
    }


def _main() -> None:
    """Run the sweep, print + mirror the winning tuning to a file, exit-code-honest."""
    n_wp = len(_WAYPOINTS)
    lines = []
    ok = False
    try:
        r = run_sweep(args.n_envs, args.total_steps, args.seed)
        b, reached = r["best"], r["reached"]
        n_all = int((reached >= n_wp).sum())
        kps, kvs = float(r["kp_scale"][b]), float(r["kv_scale"][b])
        kp = tuple(round(k * kps, 3) for k in _BASE_KP)
        kv = tuple(round(k * kvs, 3) for k in _BASE_KV)
        lines += [
            (
                f"swept {args.n_envs} gains over classical_nav's mission "
                f"({n_wp} waypoints): {n_all} reached all {n_wp}"
            ),
            f"best reaches {int(reached[b])}/{n_wp}, score={float(r['score'][b]):.3f}",
            (
                f"best pos_meas_std={float(r['pos_meas_std'][b]):.3f} "
                f"accel_noise_density={float(r['accel_noise_density'][b]):.3f}"
            ),
            f"best kp_scale={kps:.3f} kv_scale={kvs:.3f}",
            f"best PD gains: kp={kp} kv={kv}",
        ]
        ok = int(reached[b]) >= n_wp  # the best tuning completes the whole mission
        if args.dump:  # full per-env gains + scores for offline plotting
            import numpy as np

            arrs = {k: v.cpu().numpy() for k, v in r.items() if k != "best"}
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
