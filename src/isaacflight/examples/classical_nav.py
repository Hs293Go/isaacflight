"""PD point-to-point navigation on ESTIMATED state (an ESKF, not truth).

A `PDController` flies one free-flyer through a sequence of waypoints, closing the loop
over ESTIMATED state: each step synthesizes an `Imu`, a noisy `LocalPosition`, and a
`Magnetometer` from the true `State`, feeds a basic `Eskf` (IMU predict + GPS + compass
correct), and the controller flies on `eskf.state()`. The compass is always fused, for
parity with the SITL/PX4 backend: mag-less, the ESKF's yaw drifts in near-hover (as on
the mag-less field autopilots) and this fixed-yaw path diverges once yaw runs away.
Waypoint succession is event-driven: the true position must ENTER a region of attraction
around each waypoint and HOLD it for a dwell time before advancing (a missed waypoint
times out). Per-waypoint progress (reached time / timeout) -> the console + a JSON file.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -m isaacflight.examples.classical_nav --headless
"""

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

_RACER_USD = str(
    Path(__file__).resolve().parents[4]
    / "isaac-drone-racing/src/isaacrace/assets/racer.usd"
)

# A navigation path: climb, a 5 m square in the plane, then descend. Each waypoint is
# reached by dwelling in its region of attraction before the next is commanded.
_WAYPOINTS = [
    (0.0, 0.0, 1.5),  # climb from the 1.0 m spawn
    (5.0, 0.0, 1.5),  # +x
    (5.0, 5.0, 1.5),  # +y
    (0.0, 0.0, 1.5),  # diagonal return
    (0.0, 0.0, 1.0),  # descend
]
_ATTRACT_RADIUS = 0.2  # [m]: region of attraction around a waypoint
_DWELL_STEPS = 100  # steps to hold inside the region before advancing (1 s at dt=0.01)
_MAX_STEPS = 2000  # per-waypoint step cap (timeout) so a missed waypoint can't hang

parser = argparse.ArgumentParser(description="PD point-to-point nav on ESKF state")
parser.add_argument("--usd", default=_RACER_USD, help="free-flyer USD")
parser.add_argument(
    "--max_steps", type=int, default=_MAX_STEPS, help="max steps per waypoint (timeout)"
)
parser.add_argument(
    "--out", default=None, help="verdict + JSON mirror (default: console only)"
)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext  # noqa: E402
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
from isaacflight.lab.vehicle import ArticulationVehicle  # noqa: E402
from isaacflight.mavlink.geo_mag import field_ned_gauss  # noqa: E402

_DT = 0.01
_MAG_HZ = 50.0  # compass rate [Hz] -- realistic (not every 100 Hz step)
_GPS_HZ = 100.0  # GPS/correct rate [Hz]. Correcting every step is fine WITH R inflated
# (position_meas_std >> true GPS noise): gentle frequent corrections keep the estimate
# responsive (stable) AND smooth. Sparse GPS dead-reckons between fixes so the velocity
# lags and the closed loop wanders. So inflate R, don't slow the GPS.
_HOME_LAT, _HOME_LON = 47.4, 8.5  # deg (default home) for the WMM field


def _build_robot(spawn_z: float) -> Articulation:
    """Spawn ground, light, and the free-flyer at `spawn_z`; return its Articulation."""
    cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=args.usd),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, spawn_z), joint_pos={}, joint_vel={}
        ),
        actuators={},
    )
    add_ground_and_lighting()
    return Articulation(cfg)


def _fly_to(wp, robot, veh, ctl, imu, gps, mag, eskf) -> dict:
    """Fly toward `wp` on the ESTIMATE; advance once the region of attraction is held.

    Event-driven waypoint succession: the TRUE position must ENTER `_ATTRACT_RADIUS` of
    `wp` and STAY inside for `_DWELL_STEPS` (leaving resets the dwell), then we advance.
    `_MAX_STEPS` caps the wait so a missed waypoint can't hang the run.
    """
    ctl.set_position(tuple(wp))
    wp_t = torch.tensor(wp, device=args.device)
    enter_step, dwell, reached = None, 0, False
    truth = veh.read_state()
    for step in range(args.max_steps):
        veh.commit_step()
        truth = veh.read_state()  # sensors + the (honest) region check
        imu_m = imu.update(truth, _DT)
        gps_m = gps.update(truth, _DT)
        mag_m = mag.update(truth, _DT)
        eskf.predict(imu_m.accel[0], imu_m.gyro[0], _DT)
        if gps_m is not None:
            eskf.update_position(gps_m.position[0])
        if mag_m is not None:  # compass heading -> yaw observable (else drift)
            eskf.update_mag(mag_m.field[0], mag.field_enu)
        ctl.update_state(eskf.state())
        veh.apply_actuation(ctl.actuation())
        robot.write_data_to_sim()
        sim.step()
        robot.update(_DT)
        if float(torch.linalg.norm(truth.position[0] - wp_t)) < _ATTRACT_RADIUS:
            enter_step = step if enter_step is None else enter_step
            dwell += 1
            if dwell >= _DWELL_STEPS:  # held the region -> advance
                reached = True
                break
        else:
            enter_step, dwell = None, 0  # left the region -> restart the dwell
    reached_s = None  # None = timed out before dwelling in the region
    if reached and enter_step is not None:
        reached_s = round(enter_step * _DT, 2)
    return {
        "wp": [round(x, 2) for x in wp],
        "reached_s": reached_s,
        "held_s": round(dwell * _DT, 2),
        "final_pos": [round(x, 3) for x in truth.position[0].tolist()],
    }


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
    robot = _build_robot(spawn_z=1.0)  # start BELOW the first waypoint
    sim.reset()
    n = robot.num_instances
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
        position=_WAYPOINTS[0],
        # classical_sweep optimum, found on THIS mission (5 m legs, event-driven
        # succession) at N=4096: stiff kp tracks best WITH a responsive near-true-R
        # estimate (below). The old "gentle required" note held only for a laggy
        # R-inflated estimate paired with stiff gains.
        kp=(2.36, 2.36, 5.90),
        kv=(2.25, 2.25, 4.51),
        ki=(0.1, 0.1, 0.1),
        kr=(40.0, 40.0, 20.0),
        kw=(8.0, 8.0, 4.0),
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
        device=args.device,
        # Sweep-paired estimator: R near true GPS (responsive) + a looser accel process
        # noise -- the responsive estimate is what lets the stiff kp above stay stable.
        config=EskfConfig(position_meas_std=0.10, accel_noise_density=1.03),
    )
    inertia_str = [round(x, 6) for x in inertia.tolist()]
    lines.append(
        f"booted: mass={mass:.4f} kg, inertia_diag={inertia_str} mag=on (SITL parity)"
    )

    legs = [_fly_to(wp, robot, veh, ctl, imu, gps, mag, eskf) for wp in _WAYPOINTS]
    for i, m in enumerate(legs):
        status = (
            f"reached @ {m['reached_s']}s (held {m['held_s']}s)"
            if m["reached_s"] is not None
            else f"TIMEOUT (best held {m['held_s']}s)"
        )
        lines.append(f"wp{i} {m['wp']} -> {status}  pos={m['final_pos']}")
        print(f"[classical_nav] {lines[-1]}", flush=True)

    reached = sum(1 for m in legs if m["reached_s"] is not None)
    tag = "OK" if reached == len(legs) else "PARTIAL"
    lines.append(f"[{tag}] reached {reached}/{len(legs)} waypoints")
    if args.out:  # opt-in mirror; the console print is the demo's real output
        Path(args.out + ".json").write_text(
            json.dumps(legs, indent=2), encoding="utf-8"
        )
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)  # console (Isaac shows flushed stdout)
if args.out:  # opt-in file mirror (agents/CI); default run is console-only
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
sim_app.close()
