"""Full-stack SITL smoke: PX4 flies the Isaac drone to a hover via AUTO.TAKEOFF.

The end-to-end SITL check: boots the shared rig (`_sitl`), launches PX4, and runs
`Px4LockstepRunner` so PX4's actuator commands drive PhysX and the motion feeds back as
genuine `Imu`/`LocalPosition` -> HIL sensors. The loop arms + `NAV_TAKEOFF`s to `--alt`;
PX4 owns the trajectory. EXIT-HONEST (0 = climbed > 0.6 m, 1 = FAIL), so the `sitl`-tier
`tests/integration/test_sitl.py` can gate on it. Programmatic offboard is the
`sitl_waypoint_nav` / `sitl_rate_control` examples; the public-API intro is
`getting-started/sitl/`.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
        python scripts/sitl_hover.py --headless
"""

import argparse
import os

from isaaclab.app import AppLauncher

from isaacflight.mavlink.px4_process import DEFAULT_PX4_DIR

parser = argparse.ArgumentParser(
    description="PX4 SITL AUTO.TAKEOFF flies the Isaac drone"
)
parser.add_argument("--usd", default=None, help="override the airframe spec's USD")
parser.add_argument("--px4_dir", default=DEFAULT_PX4_DIR)
parser.add_argument("--steps", type=int, default=0, help="lockstep steps (0=auto-size)")
parser.add_argument("--arm_at", type=int, default=1000, help="step to start arming")
parser.add_argument("--alt", type=float, default=2.5, help="takeoff height [m]")
parser.add_argument("--out", default="/tmp/isaacflight_sitl_hover.txt")  # noqa: S108
parser.add_argument("--px4_log", default="/tmp/px4_sitl_hover.log")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaacflight import conversions  # noqa: E402
from isaacflight.examples import _sitl  # noqa: E402, PLC2701
from isaacflight.mavlink import px4_commands  # noqa: E402
from isaacflight.mavlink.command_link import Px4CommandLink  # noqa: E402
from isaacflight.mavlink.lockstep import LockstepTimeoutError  # noqa: E402
from isaacflight.mavlink.px4_process import Px4Process  # noqa: E402
from isaacflight.mavlink.runner import Px4LockstepRunner  # noqa: E402
from isaacflight.mavlink.transport import MavutilTransport  # noqa: E402

log = _sitl.SitlLog(args.out, "sitl_hover")
steps = _sitl.resolve_steps(log, args.steps, args.arm_at + 2500, "AUTO.TAKEOFF")
sim = _sitl.make_sim(args.device)
px4 = Px4Process(args.px4_dir, model="none_iris")
transport = None
cmd_transport = None
ok = False  # verdict; a crash before the OK/FAIL line leaves this False
try:
    rig = _sitl.build_iris_rig(sim, device=args.device, usd=args.usd)
    transport = rig.transport
    log(
        f"booted: iris mass={rig.mass:.3f} kg, "
        f"per-rotor max_thrust={rig.max_thrust:.3f} N (TWR 2)"
    )
    px4.launch(log_path=args.px4_log)
    cmd_transport = MavutilTransport("udpin:localhost:14540")  # arm/takeoff link
    cmd = Px4CommandLink(cmd_transport)

    runner = Px4LockstepRunner(
        vehicle=rig.vehicle,
        airframe=rig.airframe,
        sensors=[rig.imu, rig.gps],
        backend=rig.backend,
        step_physics=rig.step_physics,
        dt=_sitl.DT,
        external_wrench=rig.external_wrench,
    )
    log(f"waiting for PX4 heartbeat: {runner.start(timeout=30.0)}")
    cmd.wait_heartbeat(timeout=10)  # learns PX4's sys/comp (defaults to 1/1)
    log(f"cmd link: PX4 sys={cmd.target_system} comp={cmd.target_component}")

    armed = False
    takeoff_sent = False
    arm_step = steps  # step the craft last armed; takeoff fires ~1 s after
    max_alt = 0.0
    px4_alt = 0.0  # PX4's EKF height estimate (up [m]); LOCAL_POSITION_NED is z-down
    px4_vz = 0.0  # PX4's EKF vertical velocity estimate (up [m/s])
    for k in range(steps):
        try:
            runner.step()
        except LockstepTimeoutError as e:
            log(f"step {k}: {e}")
            break
        max_alt = max(max_alt, float(rig.vehicle.read_state().position[0][2]))

        # AUTO.TAKEOFF: pump our ~1 Hz GCS heartbeat (PX4 blocks arming with no control
        # source) + telemetry, then issue mode/arm/takeoff.
        status = cmd.pump()
        now_armed = status.armed
        if now_armed and not armed:  # just armed -> start the post-arm wait
            arm_step = k
        if armed and not now_armed:  # disarmed -> re-send takeoff next arm
            takeoff_sent = False
        armed = now_armed
        if status.local_ned is not None:  # PX4's EKF estimate (NED -> up)
            px4_alt = -status.local_ned[2]
            px4_vz = -status.local_ned[5]
        for txt in status.new_statustexts:  # PX4's preflight-failure reasons
            log(f"STATUS: {txt}")
        # Arm is TEMPORARILY_REJECTED until the EKF settles, so re-issue mode + arm
        # every 50 steps until it takes; once armed, command the takeoff once.
        if k >= args.arm_at and not armed and k % 50 == 0:
            cmd.send_command(*px4_commands.auto_takeoff_mode())
            cmd.send_command(*px4_commands.arm())
        if armed and not takeoff_sent and k >= arm_step + 25:  # just after arming
            # NAV_TAKEOFF with the CURRENT lat/lon (not 0,0 null island) + AMSL alt.
            cmd.send_command(*px4_commands.nav_takeoff(rig.home, args.alt))
            takeoff_sent = True
            log(f"ARMED at k={k} -> takeoff commanded")

        if k % 250 == 0:
            st = rig.vehicle.read_state()
            p = st.position[0].tolist()
            v = st.linear_velocity[0].tolist()
            euler = conversions.quat_xyzw_to_euler_xyz(st.attitude[0]).tolist()
            rpy = [x * 57.3 for x in euler]
            ctl = rig.backend.last_controls or []
            thr = [round(c, 2) for c in ctl[:4]]
            log(
                f"k={k} armed={armed} "
                f"pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) "
                f"vel=({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f}) "
                f"rpy=({rpy[0]:+.1f},{rpy[1]:+.1f},{rpy[2]:+.1f}) thr={thr} "
                f"px4=(z{px4_alt:+.2f},vz{px4_vz:+.2f})"  # EKF estimate vs true z/vz
            )

    ok = max_alt > 0.6
    log(f"max_alt={max_alt:.2f} armed_seen={armed} acks={cmd.acks}")
    log(f"[{'OK' if ok else 'FAIL'}] PX4-flown takeoff climbed (>0.6 m)={ok}")
except Exception as e:
    import traceback

    log("[FAIL] " + repr(e))
    log(traceback.format_exc())
finally:
    px4.kill()
    if transport is not None:
        transport.close()
    if cmd_transport is not None:
        cmd_transport.close()

print("\n".join(log.lines), flush=True)
os._exit(0 if ok else 1)  # exit code = verdict; skip Isaac's hanging close()
