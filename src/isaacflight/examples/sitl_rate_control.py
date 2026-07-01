"""SITL rate control: fly PX4 in OFFBOARD body-rate + thrust (the racing / policy seam).

Boots the shared rig (`_sitl`), launches PX4, and streams `AttitudeTarget(body_rate,
thrust)` setpoints via a `RatePilot`: PX4's RATE loop is then the ONLY PX4 controller in
the loop, so the outer loop lives in the pilot -- exactly where an RL / geometric policy
plugs in. The stand-in stabilizer levels roll/pitch, holds `--alt` on collective, and
spins yaw at `--yaw_rate`; the verdict checks PX4's measured yaw-rate tracks it.
Sits one rung below `sitl_waypoint_nav` (position); see `docs/OFFBOARD.md`.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
        python -m isaacflight.examples.sitl_rate_control --headless
"""

import argparse

from isaaclab.app import AppLauncher

from isaacflight.mavlink.px4_process import DEFAULT_PX4_DIR

parser = argparse.ArgumentParser(description="PX4 SITL OFFBOARD body-rate + thrust")
parser.add_argument("--usd", default=None, help="override the airframe spec's USD")
parser.add_argument("--px4_dir", default=DEFAULT_PX4_DIR)
parser.add_argument("--steps", type=int, default=0, help="lockstep steps (0=auto-size)")
parser.add_argument("--alt", type=float, default=1.5, help="hover height [m]")
parser.add_argument(
    "--yaw_rate", type=float, default=0.5, help="commanded yaw-rate [rad/s]"
)
parser.add_argument(
    "--hover_thrust", type=float, default=0.5, help="hover collective [0,1]"
)
parser.add_argument(
    "--prestream", type=int, default=1000, help="offboard setpoints before mode request"
)
parser.add_argument("--out", default="/tmp/isaacflight_sitl_rate.txt")  # noqa: S108
parser.add_argument("--px4_log", default="/tmp/px4_sitl_rate.log")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaacflight import conversions  # noqa: E402
from isaacflight.examples import _sitl  # noqa: E402
from isaacflight.mavlink.command_link import Px4CommandLink  # noqa: E402
from isaacflight.mavlink.lockstep import LockstepTimeoutError  # noqa: E402
from isaacflight.mavlink.offboard import Px4Commander, RatePilot  # noqa: E402
from isaacflight.mavlink.px4_process import Px4Process  # noqa: E402
from isaacflight.mavlink.runner import Px4LockstepRunner  # noqa: E402
from isaacflight.mavlink.transport import MavutilTransport  # noqa: E402

log = _sitl.SitlLog(args.out, "sitl_rate")
# prestream + arm + climb + enough spin time to average the yaw-rate.
steps = _sitl.resolve_steps(log, args.steps, args.prestream + 3500, "offboard rate")
sim = _sitl.make_sim(args.device)
px4 = Px4Process(args.px4_dir, model="none_iris")
transport = None
cmd_transport = None
try:
    rig = _sitl.build_iris_rig(sim, device=args.device, usd=args.usd)
    transport = rig.transport
    log(
        f"booted: iris mass={rig.mass:.3f} kg, "
        f"per-rotor max_thrust={rig.max_thrust:.3f} N (TWR 2)"
    )
    px4.launch(log_path=args.px4_log)
    cmd_transport = MavutilTransport("udpin:localhost:14540")
    cmd = Px4CommandLink(cmd_transport)

    # body-rate + thrust: PX4's rate loop is the only PX4 controller; our stand-in
    # stabilizer (level + altitude-hold + a commanded yaw spin) is the policy seam.
    pilot = RatePilot(
        target_alt=args.alt,
        hover_thrust=args.hover_thrust,
        yaw_rate=args.yaw_rate,
        device=args.device,
    )
    commander = Px4Commander(cmd, pilot, prestream_steps=args.prestream, retry_steps=50)

    runner = Px4LockstepRunner(
        vehicle=rig.vehicle,
        airframe=rig.airframe,
        sensors=[rig.imu, rig.gps],
        backend=rig.backend,
        step_physics=rig.step_physics,
        dt=_sitl.DT,
        external_wrench=rig.external_wrench,
        commander=commander,
    )
    log(f"waiting for PX4 heartbeat: {runner.start(timeout=30.0)}")
    cmd.wait_heartbeat(timeout=10)
    log(f"cmd link: PX4 sys={cmd.target_system} comp={cmd.target_component}")

    armed = False
    max_alt = 0.0
    px4_alt = 0.0
    px4_vz = 0.0
    yaw_meas: list[float] = []  # true body yaw-rate samples while flying
    for k in range(steps):
        try:
            runner.step()
        except LockstepTimeoutError as e:
            log(f"step {k}: {e}")
            break
        max_alt = max(max_alt, float(rig.vehicle.read_state().position[0][2]))

        # The commander (ticked in runner.step) OWNS the link; the loop only READS it.
        armed = cmd.armed
        if cmd.local_ned is not None:  # PX4's EKF estimate (NED -> up)
            px4_alt = -cmd.local_ned[2]
            px4_vz = -cmd.local_ned[5]
        if commander.last_status is not None:
            for txt in commander.last_status.new_statustexts:
                log(f"STATUS: {txt}")

        if k % 250 == 0:
            st = rig.vehicle.read_state()
            p = st.position[0].tolist()
            v = st.linear_velocity[0].tolist()
            euler = conversions.quat_xyzw_to_euler_xyz(st.attitude[0]).tolist()
            rpy = [x * 57.3 for x in euler]
            thr = [round(c, 2) for c in (rig.backend.last_controls or [])[:4]]
            wz = float(st.angular_velocity[0][2])  # true yaw-rate (tracks --yaw_rate)
            if armed:
                yaw_meas.append(wz)
            log(
                f"k={k} armed={armed} phase={commander.state} wz={wz:+.2f} "
                f"pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) "
                f"vel=({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f}) "
                f"rpy=({rpy[0]:+.1f},{rpy[1]:+.1f},{rpy[2]:+.1f}) thr={thr} "
                f"px4=(z{px4_alt:+.2f},vz{px4_vz:+.2f})"
            )

    # flew on body-rate + thrust; the verdict is PX4 tracking our commanded yaw-rate.
    meas = sum(yaw_meas) / len(yaw_meas) if yaw_meas else 0.0
    tracked = abs(meas - args.yaw_rate) <= 0.2
    ok = commander.ready and max_alt > args.alt * 0.6 and tracked
    log(f"max_alt={max_alt:.2f} armed_seen={armed} acks={cmd.acks}")
    target = f"offboard rate (yaw cmd={args.yaw_rate:+.2f} meas={meas:+.2f})"
    log(f"[{'OK' if ok else 'FAIL'}] PX4-flown {target}={ok}")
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
sim_app.close()
