"""SITL hover: a real PX4 autopilot flies the Isaac PhysX drone over MAVLink HIL.

The capstone of the SITL track. Boots Isaac, launches PX4, and runs `Px4LockstepRunner`
over a real `ArticulationVehicle` + `Quadrotor`: PX4's actuator commands drive PhysX,
and the motion feeds back as genuine `Imu`/`LocalPosition` -> HIL sensors -- closing the
loop PX4 expects (unlike the synthetic `sitl_smoke`). A command link (14540) drives PX4;
the verdict checks the TRUE position climbs.

Command modes over the same rig (`docs/OFFBOARD.md`):
  * default -- AUTO.TAKEOFF: the loop arms + `NAV_TAKEOFF`s to a fixed height (PX4 owns
    the trajectory).
  * `--offboard` -- OFFBOARD: a `Px4Commander` streams setpoints the runner ticks each
    step; PX4 tracks them (WE own the trajectory). The pilot picks the modality:
    `HoverPilot` (position hold, default), `--square s` (a `WaypointPilot` route), or
    `--rate` (a `RatePilot` -> body-rate + thrust, so only PX4's rate loop is in the
    loop -- the racing / policy seam; `--yaw_rate` spins yaw to show rate tracking).

The vehicle is PX4's own iris USD: force-at-links applies each rotor's thrust at its
rotor-link, so PhysX forms roll/pitch from the iris's native mass/inertia/arms -- what
the none_iris gains expect, with no override.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
        python -m isaacflight.examples.sitl_hover --headless
"""

import argparse
from pathlib import Path
import time

from isaaclab.app import AppLauncher

# The real iris (PegasusSim). Force-at-links applies each rotor's thrust at its rotor
# link, so PhysX forms roll/pitch from the iris's OWN arms + native 1.5 kg / inertia --
# what PX4's none_iris gains expect, so NO override. (The lumped-wrench era needed a
# single-body racer + a fit; force-at-links removed it; see docs/FORCE_MODEL.md.)
_PX4_DIR = "/home/hs293go/src/PX4-Autopilot"

# The iris airframe (USD + rotor geometry + motor) is now DATA: conf/airframe/iris.yaml.
_IRIS_DRAG = (0.5, 0.3, 0.0)  # PegasusSim iris LinearDrag (FLU body): damp x,y; no z

parser = argparse.ArgumentParser(description="PX4 SITL flies the Isaac drone (HIL)")
parser.add_argument("--usd", default=None, help="override the airframe spec's USD")
parser.add_argument("--px4_dir", default=_PX4_DIR)
parser.add_argument("--steps", type=int, default=4000, help="lockstep steps (16 s)")
parser.add_argument("--arm_at", type=int, default=1000, help="AUTO: step to arm")
parser.add_argument("--offboard", action="store_true", help="OFFBOARD, not AUTO")
parser.add_argument("--alt", type=float, default=1.5, help="offboard hover height [m]")
parser.add_argument("--square", type=float, default=0.0, help="square side [m]")
parser.add_argument("--rate", action="store_true", help="body-rate+thrust (RatePilot)")
parser.add_argument(
    "--yaw_rate", type=float, default=0.5, help="rate: yaw-rate [rad/s]"
)
parser.add_argument(
    "--hover_thrust", type=float, default=0.5, help="rate: hover collect."
)
parser.add_argument(
    "--prestream", type=int, default=1000, help="offboard setpoints before mode request"
)
parser.add_argument("--out", default="/tmp/isaacflight_sitl_hover.txt")  # noqa: S108
parser.add_argument("--px4_log", default="/tmp/px4_sitl_hover.log")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab.assets import Articulation, ArticulationCfg  # noqa: E402
import isaaclab.sim as sim_utils  # noqa: E402
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext  # noqa: E402
import omni.usd  # noqa: E402
from pxr import Gf, Usd, UsdGeom, UsdPhysics  # noqa: E402
import torch  # noqa: E402

from isaacflight import (  # noqa: E402
    Imu,
    ImuNoiseConfig,
    LocalPosition,
    LocalPositionNoiseConfig,
    conversions,
    so3,
)
from isaacflight.airframe import build_quadrotor, load_airframe  # noqa: E402
from isaacflight.examples._scene import add_ground_and_lighting  # noqa: E402
from isaacflight.lab.vehicle import ArticulationVehicle  # noqa: E402
from isaacflight.mavlink import px4_commands  # noqa: E402
from isaacflight.mavlink.command_link import Px4CommandLink  # noqa: E402
from isaacflight.mavlink.hil import GeodeticHome, HilCodec  # noqa: E402
from isaacflight.mavlink.lockstep import (  # noqa: E402
    LockstepSession,
    LockstepTimeoutError,
)
from isaacflight.mavlink.offboard import (  # noqa: E402
    HoverPilot,
    Px4Commander,
    RatePilot,
    WaypointPilot,
)
from isaacflight.mavlink.px4_backend import Px4Backend  # noqa: E402
from isaacflight.mavlink.px4_process import Px4Process  # noqa: E402
from isaacflight.mavlink.runner import Px4LockstepRunner  # noqa: E402
from isaacflight.mavlink.transport import MavutilTransport  # noqa: E402

_DT = 0.004  # 250 Hz, PX4's lockstep IMU rate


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


def _bind_transport() -> MavutilTransport:
    """Listen on tcpin:4560 (PX4 dials in); retry past a prior run's TIME_WAIT."""
    for _ in range(45):
        try:
            return MavutilTransport("tcpin:localhost:4560")
        except OSError:
            time.sleep(2)
    raise RuntimeError("could not bind tcpin:4560")


def _add_ground_pad(prim_path: str = "/World/Robot", body_name: str = "body") -> None:
    """Give the body a thin wide collision pad so it rests on the ground plane.

    The iris USD ships no collider, so without this it free-falls through the ground.
    A wide pad (vs a point) gives a stable, friction-held rest -- the real-contact fix
    for the multi-body iris's disarmed slide that a single-point soft spring caused.
    Parented under the body link so it rides with the rigid body; invisible (collision).
    """
    stage = omni.usd.get_context().get_stage()
    body = next(
        (
            p
            for p in Usd.PrimRange(stage.GetPrimAtPath(prim_path))
            if p.GetName() == body_name and p.HasAPI(UsdPhysics.RigidBodyAPI)
        ),
        None,
    )
    if body is None:
        raise RuntimeError(f"no rigid body '{body_name}' under {prim_path}")
    pad = UsdGeom.Cube.Define(stage, body.GetPath().AppendChild("ground_pad"))
    pad.GetSizeAttr().Set(1.0)
    xf = UsdGeom.Xformable(pad.GetPrim())
    xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.05))  # at the body's underside
    xf.AddScaleOp().Set(Gf.Vec3f(0.3, 0.3, 0.02))  # 0.3 x 0.3 x 0.02 m landing pad
    UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
    UsdGeom.Imageable(pad.GetPrim()).MakeInvisible()


# The craft is driven ENTIRELY by an external-force wrench. With PhysX's default
# `enable_external_forces_every_iteration=False`, the force hits only the first solver
# sub-step -> noisy velocities/accels (PhysX warns of exactly this), which corrupt the
# IMU accel + GPS velocity and make PX4's vertical loop oscillate. So apply it every
# iteration + run a velocity iteration (the fix the warning prescribes).
sim = SimulationContext(
    SimulationCfg(
        dt=_DT,
        device=args.device,
        physx=PhysxCfg(
            enable_external_forces_every_iteration=True,
            min_velocity_iteration_count=1,
        ),
    )
)
lines = []


def log(msg: str) -> None:
    """Append a line, flush to console, and mirror to the result file incrementally."""
    lines.append(msg)
    print(f"[sitl_hover] {msg}", flush=True)
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")


px4 = Px4Process(args.px4_dir, model="none_iris")
transport = None
cmd_transport = None
try:
    af = load_airframe("iris")  # conf/airframe/iris.yaml: USD + geometry + motor
    args.usd = args.usd or af.usd  # the airframe spec's USD, unless --usd overrides
    robot = _build_robot(spawn_z=0.15)  # near ground -> PX4 takes off
    _add_ground_pad()  # real collider: the iris rests on the ground (no soft spring)
    sim.reset()
    n = robot.num_instances
    # The iris USD has none_iris's native mass + inertia -- no override; force-at-links
    # forms roll/pitch from the USD's own rotor links (docs/FORCE_MODEL.md).
    mass = float(robot.root_physx_view.get_masses().sum(dim=-1)[0])
    # Data-driven: geometry + the motor (spec twr=2 -> hover at PX4 throttle ~0.5).
    quad = build_quadrotor(af, num_envs=n, device=args.device, mass=mass)
    max_thrust = mass * 9.81 / 2.0  # for the boot log below (= the spec's twr=2)
    # Force-at-links applies each thrust at its iris USD rotor-link, so PhysX forms
    # roll/pitch from the iris's own arms. rotor_xy asserts the USD link order matches
    # our (PX4 CA_ROTOR) geometry -- a silent reorder would scramble roll/pitch/yaw.
    veh = ArticulationVehicle(
        robot,
        env_origins=torch.zeros(n, 3, device=args.device),
        dt=_DT,
        body_name="body",
        rotor_xy=quad.rotor_offsets,
    )
    # Sensor noise -- enough that PX4 doesn't flag the held (constant) sensors as stale,
    # but small enough for a STABLE height estimate (the 0.5 m default GPS std fails the
    # EKF height check). Zero the IMU TURN-ON bias: a random constant accel/gyro offset
    # the EKF can't observe at hover -> a steady tilt -> the craft drifts (and varies
    # run-to-run). White noise stays (it's what keeps the sensors from going "stuck").
    imu = Imu(
        num_envs=n,
        device=args.device,
        noise=ImuNoiseConfig(gyro_turn_on_bias_sigma=0.0, accel_turn_on_bias_sigma=0.0),
    )
    gps = LocalPosition(
        num_envs=n,
        device=args.device,
        noise=LocalPositionNoiseConfig(pos_std=(0.05, 0.05, 0.05)),
    )
    log(
        f"booted: iris mass={mass:.3f} kg, "
        f"per-rotor max_thrust={max_thrust:.3f} N (TWR 2)"
    )

    transport = _bind_transport()
    codec = HilCodec()
    session = LockstepSession(codec, transport, timeout=3.0)
    home = GeodeticHome()
    # motor_order is identity: our Quadrotor rotors are defined in PX4's CA_ROTOR order,
    # so PX4 motor i drives our rotor i directly.
    backend = Px4Backend(
        session, codec, home=home, n_rotors=4, dt=_DT, device=args.device
    )
    px4.launch(log_path=args.px4_log)
    cmd_transport = MavutilTransport("udpin:localhost:14540")  # arm/takeoff link
    cmd = Px4CommandLink(cmd_transport)

    # Decimate rendering to ~30 fps (physics stays 250 Hz). In WINDOWED mode, rendering
    # every physics step starves the lockstep -> jittery sensor cadence -> slow EKF
    # convergence/arming. render=False only skips the draw; physics is identical, so the
    # (render-free) headless path is unchanged.
    render_every = max(1, round(1.0 / _DT / 30.0))  # 250 Hz / 30 ~= 8
    phys_step = [0]
    # Spin the props (the iris rotor joints are passive): drive each at a rate ~ the
    # throttle, counter-rotating (yaw_signs). Cosmetic -- the light counter-rotating
    # rotors net ~no gyroscopic torque, so flight is unchanged; force-at-links applies
    # the real thrust at the links separately.
    rotor_joint_ids = robot.find_joints(".*")[0]
    spin_dir = torch.tensor(af.yaw_signs[: len(rotor_joint_ids)], device=args.device)

    def step_physics() -> None:
        """Spin the props, push the wrench, advance PhysX one tick, refresh views."""
        if rotor_joint_ids:
            ctl = backend.last_controls
            rate = 200.0 * sum(ctl[:4]) / 4.0 if ctl else 0.0  # rad/s ~ mean throttle
            robot.write_joint_velocity_to_sim(
                (rate * spin_dir).unsqueeze(0).expand(n, -1), joint_ids=rotor_joint_ids
            )
        robot.write_data_to_sim()
        phys_step[0] += 1
        sim.step(render=phys_step[0] % render_every == 0)
        robot.update(_DT)

    zero3 = torch.zeros(n, 3, device=args.device)
    drag_coeff = torch.tensor(_IRIS_DRAG, device=args.device)  # body-frame linear drag

    def external_wrench(state):
        """Pegasus iris body-frame linear drag (damps the horizontal creep it carries).

        `-diag(dx,dy,dz) @ v_body`; the ground is now a real collider, not a force.
        """
        att_inv = so3.quat_conjugate(state.attitude)
        v_body = so3.quat_rotate(att_inv, state.linear_velocity)
        return -v_body * drag_coeff, zero3

    # OFFBOARD: a pilot streams setpoints and Px4Commander drives the pre-stream ->
    # OFFBOARD -> arm handshake; the runner ticks it each step. The command link is then
    # owned by the commander, so the loop only READS it. None=AUTO. --square s flies a
    # side-s square (climb to centre, the 4 corners, back to centre); else a hover.
    commander = None
    pilot = None
    if args.offboard:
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
            waypoints = torch.tensor(route, device=args.device)
            # tolerance 0.3 m skips PX4's slow asymptotic final approach; a short dwell
            # (40 steps ~ 0.16 s in-tolerance) settles the corner without stalling.
            pilot = WaypointPilot(waypoints, tolerance=0.3, min_dwell_steps=40)
        elif args.rate:
            # body-rate + thrust: PX4's rate loop is the only PX4 controller; our
            # stabilizer (level + altitude-hold + a yaw spin) is the policy seam.
            pilot = RatePilot(
                target_alt=args.alt,
                hover_thrust=args.hover_thrust,
                yaw_rate=args.yaw_rate,
                device=args.device,
            )
        else:
            pilot = HoverPilot(torch.tensor([0.0, 0.0, args.alt], device=args.device))
        commander = Px4Commander(
            cmd, pilot, prestream_steps=args.prestream, retry_steps=50
        )

    runner = Px4LockstepRunner(
        vehicle=veh,
        airframe=quad,
        sensors=[imu, gps],
        backend=backend,
        step_physics=step_physics,
        dt=_DT,
        external_wrench=external_wrench,
        commander=commander,
    )
    log(f"waiting for PX4 heartbeat: {runner.start(timeout=30.0)}")
    cmd.wait_heartbeat(timeout=10)  # learns PX4's sys/comp (defaults to 1/1)
    log(f"cmd link: PX4 sys={cmd.target_system} comp={cmd.target_component}")

    armed = False
    takeoff_sent = False
    arm_step = args.steps  # step the craft last armed; takeoff fires ~1 s after
    max_alt = 0.0
    px4_alt = 0.0  # PX4's EKF height estimate (up [m]); LOCAL_POSITION_NED is z-down
    px4_vz = 0.0  # PX4's EKF vertical velocity estimate (up [m/s])
    yaw_meas: list[float] = []  # --rate: true body yaw-rate samples while flying
    for k in range(args.steps):
        try:
            runner.step()
        except LockstepTimeoutError as e:
            log(f"step {k}: {e}")
            break
        # No state manipulation -- the soft `ground_wrench` (a real force the IMU sees)
        # rests the craft while disarmed and catches the spin-up dip once armed.
        z = float(veh.read_state().position[0][2])
        max_alt = max(max_alt, z)

        if args.offboard:
            # The commander (ticked in runner.step) OWNS the link -- it streams
            # setpoints, pumps telemetry, and drives the pre-stream -> OFFBOARD -> arm
            # FSM. The loop only READS it (a second pump here would steal its messages).
            armed = cmd.armed
            if cmd.local_ned is not None:  # PX4's EKF estimate (NED -> up)
                px4_alt = -cmd.local_ned[2]
                px4_vz = -cmd.local_ned[5]
            if commander.last_status is not None:
                for txt in commander.last_status.new_statustexts:
                    log(f"STATUS: {txt}")
        else:
            # AUTO.TAKEOFF: pump our ~1 Hz GCS heartbeat (PX4 blocks arming with no
            # control source) + telemetry, then issue mode/arm/takeoff.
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
                cmd.send_command(*px4_commands.nav_takeoff(home, 2.5))
                takeoff_sent = True
                log(f"ARMED at k={k} -> takeoff commanded")

        if k % 250 == 0:
            st = veh.read_state()
            p = st.position[0].tolist()
            v = st.linear_velocity[0].tolist()
            euler = conversions.quat_xyzw_to_euler_xyz(st.attitude[0]).tolist()
            rpy = [x * 57.3 for x in euler]
            ctl = backend.last_controls or []
            thr = [round(c, 2) for c in ctl[:4]]
            phase = f" phase={commander.state}" if args.offboard else ""
            if args.square > 0.0:  # which square corner we're chasing
                phase += f" wp={pilot.index}/{pilot.num_waypoints - 1}"
            if args.rate:  # true body yaw-rate (should track --yaw_rate)
                wz = float(st.angular_velocity[0][2])
                if armed:
                    yaw_meas.append(wz)
                phase += f" wz={wz:+.2f}"
            log(
                f"k={k} armed={armed}{phase} "
                f"pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) "
                f"vel=({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f}) "
                f"rpy=({rpy[0]:+.1f},{rpy[1]:+.1f},{rpy[2]:+.1f}) thr={thr} "
                f"px4=(z{px4_alt:+.2f},vz{px4_vz:+.2f})"  # EKF estimate vs true z/vz
            )

        if args.offboard and args.square > 0.0 and pilot.done:  # route done -> stop
            log(f"route complete at k={k}")
            break

    if args.offboard and args.square > 0.0:  # flew OFFBOARD AND completed the route
        ok = commander.ready and pilot.done and max_alt > args.alt * 0.6
        wp = f"{pilot.index}/{pilot.num_waypoints - 1}"
        target = f"offboard square (wp={wp} done={pilot.done})"
    elif (
        args.offboard and args.rate
    ):  # flew on body-rate + thrust; PX4 tracked our rate
        meas = sum(yaw_meas) / len(yaw_meas) if yaw_meas else 0.0
        tracked = abs(meas - args.yaw_rate) <= 0.2
        ok = commander.ready and max_alt > args.alt * 0.6 and tracked
        target = f"offboard rate (yaw cmd={args.yaw_rate:+.2f} meas={meas:+.2f})"
    elif args.offboard:  # entered OFFBOARD + armed AND climbed toward the setpoint
        ok = commander.ready and max_alt > args.alt * 0.6
        target = f"offboard hover (state={commander.state}, >{args.alt * 0.6:.1f} m)"
    else:
        ok = max_alt > 0.6
        target = "takeoff climbed (>0.6 m)"
    log(f"max_alt={max_alt:.2f} armed_seen={armed} acks={cmd.acks}")
    log(f"[{'OK' if ok else 'FAIL'}] PX4-flown {target}={ok}")
except Exception as e:
    import traceback

    log("[FAIL] " + repr(e))
    lines.append(traceback.format_exc())
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
finally:
    px4.kill()
    if transport is not None:
        transport.close()
    if cmd_transport is not None:
        cmd_transport.close()

print("\n".join(lines), flush=True)
sim_app.close()
