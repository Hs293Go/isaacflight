"""SITL waypoint nav: fly PX4 in OFFBOARD position control (WE own the trajectory).

Boots the shared rig (`_sitl`), launches PX4, and streams local-position setpoints that
PX4's controllers track: a `Px4Commander` drives the pre-stream -> OFFBOARD -> arm
handshake and the runner ticks it each step. Default holds a `--alt` hover at origin;
`--square s` flies a `WaypointPilot` route (climb to centre, the 4 corners, close, then
centre). The command link is owned by the commander, so the loop only READS it. Sits one
rung above `sitl_rate_control` (body-rate); see `docs/OFFBOARD.md`.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
        python -m isaacflight.examples.sitl_waypoint_nav --headless --square 1.5
"""

import argparse

from isaaclab.app import AppLauncher

from isaacflight.mavlink.px4_process import DEFAULT_PX4_DIR

parser = argparse.ArgumentParser(
    description="PX4 SITL OFFBOARD position (hover / square)"
)
parser.add_argument("--usd", default=None, help="override the airframe spec's USD")
parser.add_argument("--px4_dir", default=DEFAULT_PX4_DIR)
parser.add_argument("--steps", type=int, default=0, help="lockstep steps (0=auto-size)")
parser.add_argument("--alt", type=float, default=1.5, help="hover / route height [m]")
parser.add_argument(
    "--square", type=float, default=0.0, help="square side [m] (0=hover)"
)
parser.add_argument(
    "--prestream", type=int, default=1000, help="offboard setpoints before mode request"
)
parser.add_argument("--out", default="/tmp/isaacflight_sitl_waypoint.txt")  # noqa: S108
parser.add_argument("--px4_log", default="/tmp/px4_sitl_waypoint.log")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

import torch  # noqa: E402

from isaacflight import conversions  # noqa: E402
from isaacflight.examples import _sitl  # noqa: E402
from isaacflight.mavlink.command_link import Px4CommandLink  # noqa: E402
from isaacflight.mavlink.lockstep import LockstepTimeoutError  # noqa: E402
from isaacflight.mavlink.offboard import (  # noqa: E402
    HoverPilot,
    Px4Commander,
    WaypointPilot,
)
from isaacflight.mavlink.px4_process import Px4Process  # noqa: E402
from isaacflight.mavlink.runner import Px4LockstepRunner  # noqa: E402
from isaacflight.mavlink.transport import MavutilTransport  # noqa: E402

log = _sitl.SitlLog(args.out, "sitl_waypoint")
route: list[tuple[float, float, float]] = []
if args.square > 0.0:
    h = args.square / 2.0  # half-side -> corners at (+-h, +-h)
    route = [
        (0.0, 0.0, args.alt),  # climb to centre first
        (h, h, args.alt),
        (-h, h, args.alt),
        (-h, -h, args.alt),
        (h, -h, args.alt),
        (h, h, args.alt),  # close the square
        (0.0, 0.0, args.alt),  # return to centre
    ]
    need = args.prestream + 2000 + len(route) * 900  # arm + a leg-and-settle per wp
    mission = f"offboard square (side {args.square:.1f} m)"
else:
    need = args.prestream + 3000  # prestream + arm + climb + settle
    mission = "offboard hover"
steps = _sitl.resolve_steps(log, args.steps, need, mission)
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

    if args.square > 0.0:
        waypoints = torch.tensor(route, device=args.device)
        # tolerance 0.3 m skips PX4's slow asymptotic final approach; a short dwell
        # (40 steps ~ 0.16 s in-tolerance) settles the corner without stalling.
        pilot = WaypointPilot(waypoints, tolerance=0.3, min_dwell_steps=40)
    else:
        pilot = HoverPilot(torch.tensor([0.0, 0.0, args.alt], device=args.device))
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
    for k in range(steps):
        try:
            runner.step()
        except LockstepTimeoutError as e:
            log(f"step {k}: {e}")
            break
        max_alt = max(max_alt, float(rig.vehicle.read_state().position[0][2]))

        # The commander (ticked in runner.step) OWNS the link -- it streams setpoints,
        # pumps telemetry, and drives the pre-stream -> OFFBOARD -> arm FSM. The loop
        # READS it (a second pump here would steal its messages).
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
            wp = (
                f" wp={pilot.index}/{pilot.num_waypoints - 1}"
                if args.square > 0
                else ""
            )
            log(
                f"k={k} armed={armed} phase={commander.state}{wp} "
                f"pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) "
                f"vel=({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f}) "
                f"rpy=({rpy[0]:+.1f},{rpy[1]:+.1f},{rpy[2]:+.1f}) thr={thr} "
                f"px4=(z{px4_alt:+.2f},vz{px4_vz:+.2f})"
            )

        if args.square > 0.0 and pilot.done:  # route complete -> stop early
            log(f"route complete at k={k}")
            break

    if args.square > 0.0:  # flew OFFBOARD AND completed the route
        ok = commander.ready and pilot.done and max_alt > args.alt * 0.6
        wp = f"{pilot.index}/{pilot.num_waypoints - 1}"
        target = f"offboard square (wp={wp} done={pilot.done})"
    else:  # entered OFFBOARD + armed AND climbed toward the setpoint
        ok = commander.ready and max_alt > args.alt * 0.6
        target = f"offboard hover (state={commander.state}, >{args.alt * 0.6:.1f} m)"
    log(f"max_alt={max_alt:.2f} armed_seen={armed} acks={cmd.acks}")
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
