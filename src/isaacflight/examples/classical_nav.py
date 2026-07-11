"""PD trajectory tracking on ESTIMATED state (an ESKF) -- or ground truth.

A `PDController` flies one free-flyer along a MINIMUM-SNAP trajectory, closing the loop
over ESTIMATED state: each step synthesizes an `Imu`, a noisy `LocalPosition`, and a
`Magnetometer` from the true `State`, feeds a basic `Eskf` (IMU predict + GPS + compass
correct), and the controller flies on `eskf.state()`. The reference `r(t)` -- position
AND velocity/acceleration/body-rate feed-forward -- is a smooth min-snap spline through
SADDLE circuit (two Split-S loops on a figure-8), built inline by `minsnap` at startup.
The score is the standard min-snap TRACKING error -- how tightly the flown path hugs
`r(t)`, as position-error RMS and max over the WHOLE lap (Mellinger & Kumar 2011; Lee et
al. 2010). The knot is tied (closed loop), so the drone spawns MOVING at `r'(0)`; the
circuit peaks ~28 deg, flown with the PD tilt limit OFF. The compass is always fused for
SITL/PX4 parity -- mag-less, the ESKF yaw drifts in near-hover and this fixed-yaw path
diverges. `--no-estimator` bypasses the ESKF to close the loop on the TRUE state --
the control ceiling (best achievable tracking with perfect feedback).

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -m isaacflight.examples.classical_nav --headless
"""

import argparse
import math
from pathlib import Path
from typing import cast

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="PD trajectory tracking on ESKF state")
parser.add_argument("--usd", default=None, help="free-flyer USD (default: vendored)")
parser.add_argument(
    "--estimator",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="fly on the ESKF estimate (--no-estimator flies on the true state)",
)
parser.add_argument(
    "--wind", type=float, default=0.0, help="steady wind speed [m/s], blowing +x (ENU)"
)
parser.add_argument(
    "--gust", type=float, default=0.0, help="OU gust std [m/s] (tau 1 s) atop --wind"
)
parser.add_argument("--out", default=None, help="verdict mirror (console-only default)")
parser.add_argument("--dump", default=None, help="save ts/ref/true/err to .npz")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from isaacflight import (  # noqa: E402
    Eskf,
    EskfConfig,
    Imu,
    ImuMeasurement,
    ImuNoiseConfig,
    LocalPosition,
    LocalPositionNoiseConfig,
    Magnetometer,
    MagnetometerNoiseConfig,
    PDController,
    State,
    WindCfg,
    WindField,
    so3,
)
from isaacflight.assets import asset_path  # noqa: E402
from isaacflight.examples._scene import add_ground_and_lighting  # noqa: E402
from isaacflight.examples._trajectory import saddle  # noqa: E402
from isaacflight.lab.vehicle import ArticulationVehicle  # noqa: E402
from isaacflight.mavlink.geo_mag import field_ned_gauss  # noqa: E402
from isaacflight.quadrotor import BodyDrag  # noqa: E402

_USD = args.usd or str(asset_path("racer.usd"))

_DT = 0.01
_MAG_HZ = 50.0  # compass rate [Hz] -- realistic (not every 100 Hz step)
_GPS_HZ = 100.0  # GPS/correct rate [Hz]. Correcting every step is fine WITH R inflated
# (position_meas_std >> true GPS noise): gentle frequent corrections keep the estimate
# responsive (stable) AND smooth. Sparse GPS dead-reckons between fixes so the velocity
# lags and the closed loop wanders. So inflate R, don't slow the GPS.
_HOME_LAT, _HOME_LON = 47.4, 8.5  # deg (default home) for the WMM field
_G = 9.81
# Racer aero for the wind option: OQCRL's 5-inch rotor drag (isaac-drone-racing
# `dynamics.PARAMS_5INCH`: drag accel = -k_i * v_body_i * sum(W)), evaluated at the
# hover rotor speed -- k_w * sum(W^2) = g at hover, so sum(W)_hover = 2*sqrt(g/k_w) --
# and scaled by the craft mass into a linear body-FLU drag [N/(m/s)]. The rotor-drag
# model has no z term. Applied against the AIR-relative velocity when wind is on.
_KX, _KY, _KW = 4.85e-5, 7.28e-5, 2.49e-6  # OQCRL params_5inch


# With the estimator optional, its sensor suite (IMU + GPS + compass) and predict/
# update cycle live in one wrapper, built only when the ESKF is in the loop.
class Estimator:
    """The ESKF plus its sensor suite (IMU + GPS + compass); truth in, estimate out."""

    def __init__(self, init: State, num_envs: int, device: str):
        """Build the estimator's sensor suite for `num_envs` and `device`."""
        # Estimation: a noisy IMU + GPS feeding a basic ESKF, init'd from the spawn
        # pose. Calibrated IMU (no turn-on bias), autopilot-style: an R-inflated filter
        # can't observe a constant accel bias, so a turn-on bias would drift velocity.
        imu_noise = ImuNoiseConfig(
            accel_turn_on_bias_sigma=0.0, gyro_turn_on_bias_sigma=0.0
        )
        gps_noise = LocalPositionNoiseConfig(pos_std=(0.02, 0.02, 0.02))
        self._imu = Imu(num_envs=num_envs, device=device, noise=imu_noise)
        self._gps = LocalPosition(
            num_envs=num_envs, device=device, update_rate=_GPS_HZ, noise=gps_noise
        )
        # Compass (always fused, for SITL/PX4 parity): reuse the SITL thread's WMM
        # (geo_mag) for the world-ENU field -> heading (yaw) fusion. Without it the
        # ESKF's yaw is unobservable in near-hover and this fixed-yaw path diverges once
        # yaw runs away.
        bn, be, bd = field_ned_gauss(_HOME_LAT, _HOME_LON)
        mag_noise = MagnetometerNoiseConfig()
        self._mag = Magnetometer(
            num_envs=num_envs,
            device=device,
            update_rate=_MAG_HZ,
            field_enu=(be, bn, -bd),
            noise=mag_noise,
        )
        self._eskf = Eskf(
            position=init.position[0],
            attitude=init.attitude[0],
            velocity=init.linear_velocity[0],  # spawn MOVING -> no warmup transient
            device=device,
            # Sweep-paired estimator for the saddle: a moderately responsive R (0.054)
            # with a looser accel process noise -- the pairing the sweep found for this
            # circuit.
            config=EskfConfig(position_meas_std=0.054, accel_noise_density=1.768),
        )

    def _predict(self, truth: State):
        """Feed the ESKF with a new IMU measurement (from the true state)."""
        # rate 0 -> emits every step (never None)
        imu_m = cast(ImuMeasurement, self._imu.update(truth, _DT))
        self._eskf.predict(imu_m.accel[0], imu_m.gyro[0], _DT)

    def _update(self, truth: State):
        """Feed the ESKF with new GPS and compass measurements (from the true state)."""
        gps_m = self._gps.update(truth, _DT)
        mag_m = self._mag.update(truth, _DT)
        if gps_m is not None:
            self._eskf.update_position(gps_m.position[0])
        if mag_m is not None:  # compass heading -> yaw observable (else drift)
            self._eskf.update_mag(mag_m.field[0], self._mag.field_enu)

    def step(self, truth: State) -> State:
        """Return the ESKF's current state estimate."""
        self._predict(truth)
        self._update(truth)
        return self._eskf.state()


def _build_robot(spawn, spawn_vel) -> Articulation:
    """Spawn ground, light, and the free-flyer at r(0), moving at r'(0); return it."""
    cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=_USD),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=spawn, lin_vel=spawn_vel, joint_pos={}, joint_vel={}
        ),
        actuators={},
    )
    add_ground_and_lighting()
    return Articulation(cfg)


sim = SimulationContext(
    SimulationCfg(
        dt=_DT,
        device=args.device,
        # 1 free-flyer: shrink the GPU contact buffers (the defaults reserve ~GBs and
        # OOM under contention). Physics is unchanged -- only the contact ceilings drop.
        physx=PhysxCfg(
            gpu_found_lost_pairs_capacity=2**16,
            gpu_max_rigid_contact_count=2**18,
            gpu_max_rigid_patch_count=2**14,
        ),
    )
)
lines = []
try:
    # generate the closed circuit inline (pos/vel/accel + flatness body-rate ff)
    ts_np, pos_np, vel_np, acc_np, omega_np = saddle(_DT)
    ref_pos = torch.tensor(pos_np, dtype=torch.float32, device=args.device)  # (T, 3)
    lines.append(
        f"circuit: {pos_np.shape[0]} steps ({pos_np.shape[0] * _DT:.1f}s), "
        f"length: {np.trapz(np.linalg.norm(np.diff(pos_np, axis=0), axis=1)):.2f} m, "
        f"velocity magnitude max={np.linalg.norm(vel_np, axis=1).max():.2f} m/s, "
        f"mean={np.linalg.norm(vel_np, axis=1).mean():.2f} m/s, "
    )
    ref_vel = torch.tensor(vel_np, dtype=torch.float32, device=args.device)
    ref_acc = torch.tensor(acc_np, dtype=torch.float32, device=args.device)
    ref_omega = torch.tensor(omega_np, dtype=torch.float32, device=args.device)
    steps = ref_pos.shape[0]
    r0, v0 = pos_np[0], vel_np[0]  # spawn ON the circuit, MOVING at r'(0) (knot tied)
    spawn = (float(r0[0]), float(r0[1]), float(r0[2]))
    spawn_vel = (float(v0[0]), float(v0[1]), float(v0[2]))

    robot = _build_robot(spawn, spawn_vel)
    sim.reset()
    n = robot.num_instances
    # init_state.lin_vel isn't applied by reset; write r'(0) so the drone STARTS on the
    # moving circuit (else it lags the reference and spikes at t=0).
    root_vel = torch.zeros(n, 6, device=args.device)
    root_vel[:, :3] = torch.tensor(spawn_vel, device=args.device)
    robot.write_root_velocity_to_sim(root_vel)
    mass = float(robot.root_physx_view.get_masses().sum(dim=-1)[0])
    bid = int(robot.find_bodies("body")[0][0])
    inertia_full = robot.root_physx_view.get_inertias()[0, bid].reshape(3, 3)
    inertia = torch.diagonal(inertia_full).to(args.device).clamp_min(1e-6)
    # SourceOne racer rotor layout (CAD arm offsets) for the control allocation.
    rotor_x = (-0.1008, 0.1008, -0.1008, 0.1008)
    rotor_y = (-0.0766, -0.0766, 0.0766, 0.0766)
    ctl = PDController(
        rotor_x=rotor_x,
        rotor_y=rotor_y,
        mass=mass,
        dt=_DT,
        inertia=inertia,
        position=spawn,
        # classical_sweep optimum on the SADDLE circuit's tracking RMS (the min-snap
        # hug): the velocity/accel/body-rate feed-forward (set per step) does the bulk
        # on the aggressive 3D circuit -- the flatness body-rate term (ff on the
        # attitude loop) is what drops it to ~1.8 cm RMS on ground truth (~5 cm on the
        # ESKF estimate, where the filter's noise floor then dominates); kp/kv tighten
        # the residual.
        kp=(3.15, 3.15, 7.89),
        kv=(5.90, 5.90, 11.80),
        ki=(0.1, 0.1, 0.1),
        kr=(40.0, 40.0, 20.0),
        kw=(8.0, 8.0, 4.0),
        tilt_limit=False,  # the saddle's feed-forward needs up to ~28 deg tilt
    ).to(args.device)
    veh = ArticulationVehicle(
        robot,
        env_origins=torch.zeros(n, 3, device=args.device),
        dt=_DT,
        body_name="body",
    )

    # Optional wind: a steady + OU-gust field, felt through the OQCRL rotor drag on
    # the AIR-relative velocity (a force model; off by default, so the still-air
    # baseline stays byte-identical to the documented numbers).
    wind = drag = None
    if args.wind > 0.0 or args.gust > 0.0:
        wind = WindField(
            WindCfg(steady=(args.wind, 0.0, 0.0), gust_std=args.gust), n, args.device
        )
        w_sum_hover = 2.0 * math.sqrt(_G / _KW)  # sum of the 4 hover rotor speeds
        drag = BodyDrag(
            linear=(mass * _KX * w_sum_hover, mass * _KY * w_sum_hover, 0.0)
        ).to(args.device)

    veh.commit_step()
    init = veh.read_state()

    est = Estimator(init, num_envs=n, device=args.device) if args.estimator else None
    inertia_str = [round(x, 6) for x in inertia.tolist()]
    fb = "ESKF estimate (mag=on, SITL parity)" if est is not None else "ground truth"
    lines.append(
        f"booted: mass={mass:.4f} kg, inertia_diag={inertia_str} feedback={fb}"
    )
    if wind is not None:
        lines.append(
            f"wind: steady {args.wind:.1f} m/s +x, gusts {args.gust:.1f} m/s "
            "(OQCRL 5-inch rotor drag at hover)"
        )

    # Track the trajectory: set the per-step reference (pos + vel/accel feed-forward),
    # estimate, control, and log the TRUE tracking error ||p - r(t)|| (on truth).
    err = torch.zeros(steps, device=args.device)
    true_pos = torch.zeros(steps, 3, device=args.device)
    for k in range(steps):
        truth = veh.read_state()  # accel = finite-diff vs the last commit (v_{k-1})
        state_feedback = est.step(truth) if est is not None else truth

        # per-step reference + feed-forward (trajectory track)
        ctl.set_reference(ref_pos[k], ref_vel[k], ref_acc[k], ref_omega[k])
        ctl.update_state(state_feedback)
        act = ctl.actuation()
        if wind is not None and drag is not None:
            w_vel = wind.step(_DT)
            v_rel = truth.linear_velocity - w_vel  # drag opposes the AIR-relative v
            vel_body = so3.quat_rotate(so3.quat_conjugate(truth.attitude), v_rel)
            act.body_force = drag.force(vel_body)
        veh.apply_actuation(act)
        veh.commit_step()  # latch v_k for the NEXT accel finite-diff (else IMU accel=0)
        robot.write_data_to_sim()
        sim.step()
        robot.update(_DT)
        err[k] = torch.linalg.norm(truth.position[0] - ref_pos[k])
        true_pos[k] = truth.position[0]

    e = err.cpu().numpy()  # ||p - r(t)|| over the whole trajectory (the min-snap hug)
    delta = true_pos.cpu().numpy() - pos_np  # (T, 3) true - reference
    rms = float(np.sqrt((e**2).mean()))
    exy = float(np.sqrt((np.linalg.norm(delta[:, :2], axis=1) ** 2).mean()))
    ez = float(np.sqrt((delta[:, 2] ** 2).mean()))
    src = "the ESKF estimate" if est is not None else "ground-truth state"
    lines.append(f"trajectory: {steps} steps ({steps * _DT:.1f}s), tracked on {src}")
    # Standard min-snap tracking metric (Mellinger & Kumar 2011; Lee et al. 2010): how
    # tightly the flown path HUGS the reference over the whole flight (no steady state).
    lines.append(
        f"tracking error: RMS {rms * 100:.1f} cm, max {e.max() * 100:.1f} cm "
        f"(horizontal {exy * 100:.1f} cm, vertical {ez * 100:.1f} cm)"
    )
    print("\n".join(f"[classical_nav] {ln}" for ln in lines[-2:]), flush=True)
    if args.dump:
        np.savez(
            args.dump,
            ts=ts_np,
            ref=pos_np,
            true=true_pos.cpu().numpy(),
            err=e,
            rms=rms,
        )
        lines.append(f"dumped tracking geometry -> {args.dump}")
except Exception as ex:
    import traceback

    lines += ["[FAIL] " + repr(ex), traceback.format_exc()]

print("\n".join(lines), flush=True)  # console (Isaac shows flushed stdout)
if args.out:  # opt-in file mirror (agents/CI); default run is console-only
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
sim_app.close()
