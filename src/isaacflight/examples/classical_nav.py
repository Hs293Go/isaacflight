"""PD trajectory tracking on ESTIMATED state (an ESKF, not truth).

A `PDController` flies one free-flyer along a MINIMUM-SNAP trajectory, closing the loop
over ESTIMATED state: each step synthesizes an `Imu`, a noisy `LocalPosition`, and a
`Magnetometer` from the true `State`, feeds a basic `Eskf` (IMU predict + GPS + compass
correct), and the controller flies on `eskf.state()`. The reference `r(t)` -- position
AND velocity/acceleration feed-forward -- is a smooth min-snap spline through a closed
SADDLE circuit (two Split-S loops on a figure-8), built inline by `minsnap` at startup.
The score is the standard min-snap TRACKING error -- how tightly the flown path hugs
`r(t)`, as position-error RMS and max over the WHOLE lap (Mellinger & Kumar 2011; Lee et
al. 2010). The knot is tied (closed loop), so the drone spawns MOVING at `r'(0)`; the
circuit peaks ~28 deg, flown with the PD tilt limit OFF. The compass is always fused for
SITL/PX4 parity -- mag-less, the ESKF yaw drifts in near-hover and this fixed-yaw path
diverges.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -m isaacflight.examples.classical_nav --headless
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

_RACER_USD = str(
    Path(__file__).resolve().parents[4]
    / "isaac-drone-racing/src/isaacrace/assets/racer.usd"
)

parser = argparse.ArgumentParser(description="PD trajectory tracking on ESKF state")
parser.add_argument("--usd", default=_RACER_USD, help="free-flyer USD")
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
    ImuNoiseConfig,
    LocalPosition,
    LocalPositionNoiseConfig,
    Magnetometer,
    MagnetometerNoiseConfig,
    PDController,
)
from isaacflight.examples._scene import add_ground_and_lighting  # noqa: E402
from isaacflight.examples._trajectory import saddle  # noqa: E402
from isaacflight.lab.vehicle import ArticulationVehicle  # noqa: E402
from isaacflight.mavlink.geo_mag import field_ned_gauss  # noqa: E402

_DT = 0.01
_MAG_HZ = 50.0  # compass rate [Hz] -- realistic (not every 100 Hz step)
_GPS_HZ = 100.0  # GPS/correct rate [Hz]. Correcting every step is fine WITH R inflated
# (position_meas_std >> true GPS noise): gentle frequent corrections keep the estimate
# responsive (stable) AND smooth. Sparse GPS dead-reckons between fixes so the velocity
# lags and the closed loop wanders. So inflate R, don't slow the GPS.
_HOME_LAT, _HOME_LON = 47.4, 8.5  # deg (default home) for the WMM field


def _build_robot(spawn, spawn_vel) -> Articulation:
    """Spawn ground, light, and the free-flyer at r(0), moving at r'(0); return it."""
    cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=args.usd),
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
    ts_np, pos_np, vel_np, acc_np = saddle(_DT)  # generate the closed circuit inline
    ref_pos = torch.tensor(pos_np, dtype=torch.float32, device=args.device)  # (T, 3)
    ref_vel = torch.tensor(vel_np, dtype=torch.float32, device=args.device)
    ref_acc = torch.tensor(acc_np, dtype=torch.float32, device=args.device)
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
        # hug): the velocity/accel feed-forward (set per step) does the bulk on the
        # aggressive 3D circuit; kp/kv tighten the residual to ~9-10 cm RMS.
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

    # Estimation: a noisy IMU + GPS feeding a basic ESKF, init'd from the spawn pose.
    # Calibrated IMU (no turn-on bias), autopilot-style: an R-inflated filter can't
    # observe a constant accel bias, so a turn-on bias would drift velocity.
    imu_noise = ImuNoiseConfig(
        accel_turn_on_bias_sigma=0.0, gyro_turn_on_bias_sigma=0.0
    )
    gps_noise = LocalPositionNoiseConfig(pos_std=(0.02, 0.02, 0.02))
    imu = Imu(num_envs=n, device=args.device, noise=imu_noise)
    gps = LocalPosition(
        num_envs=n, device=args.device, update_rate=_GPS_HZ, noise=gps_noise
    )
    # Compass (always fused, for SITL/PX4 parity): reuse the SITL thread's WMM (geo_mag)
    # for the world-ENU field -> heading (yaw) fusion. Without it the ESKF's yaw is
    # unobservable in near-hover and this fixed-yaw path diverges once yaw runs away.
    bn, be, bd = field_ned_gauss(_HOME_LAT, _HOME_LON)
    mag_noise = MagnetometerNoiseConfig()
    mag = Magnetometer(
        num_envs=n,
        device=args.device,
        update_rate=_MAG_HZ,
        field_enu=(be, bn, -bd),
        noise=mag_noise,
    )
    veh.commit_step()
    init = veh.read_state()
    eskf = Eskf(
        position=init.position[0],
        attitude=init.attitude[0],
        velocity=init.linear_velocity[0],  # spawn MOVING -> no warmup transient
        device=args.device,
        # Sweep-paired estimator for the saddle: a moderately responsive R (0.054) with
        # a looser accel process noise -- the pairing the sweep found for this circuit.
        config=EskfConfig(position_meas_std=0.054, accel_noise_density=1.768),
    )
    inertia_str = [round(x, 6) for x in inertia.tolist()]
    lines.append(
        f"booted: mass={mass:.4f} kg, inertia_diag={inertia_str} mag=on (SITL parity)"
    )

    # Track the trajectory: set the per-step reference (pos + vel/accel feed-forward),
    # estimate, control, and log the TRUE tracking error ||p - r(t)|| (on truth).
    err = torch.zeros(steps, device=args.device)
    true_pos = torch.zeros(steps, 3, device=args.device)
    for k in range(steps):
        truth = veh.read_state()  # accel = finite-diff vs the last commit (v_{k-1})
        imu_m = imu.update(truth, _DT)
        gps_m = gps.update(truth, _DT)
        mag_m = mag.update(truth, _DT)
        eskf.predict(imu_m.accel[0], imu_m.gyro[0], _DT)
        if gps_m is not None:
            eskf.update_position(gps_m.position[0])
        if mag_m is not None:  # compass heading -> yaw observable (else drift)
            eskf.update_mag(mag_m.field[0], mag.field_enu)
        ctl._sp_pos = ref_pos[k]  # per-step reference + feed-forward (trajectory track)
        ctl._sp_vel = ref_vel[k]
        ctl._sp_acc = ref_acc[k]
        ctl.update_state(eskf.state())
        veh.apply_actuation(ctl.actuation())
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
    lines.append(
        f"trajectory: {steps} steps ({steps * _DT:.1f}s), tracked on the ESKF estimate"
    )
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
