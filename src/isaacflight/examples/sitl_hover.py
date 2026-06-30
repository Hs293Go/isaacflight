"""SITL hover: a real PX4 autopilot flies the Isaac PhysX drone over MAVLink HIL.

The capstone of the SITL track. Boots Isaac, launches PX4, and runs `Px4LockstepRunner`
over a real `ArticulationVehicle` + `Quadrotor`: PX4's actuator commands drive PhysX,
and the motion feeds back as genuine `Imu`/`LocalPosition` -> HIL sensors -- closing the
loop PX4 expects (unlike the synthetic `sitl_smoke`). A command link (udpin:14540) arms
and commands AUTO.TAKEOFF; the verdict checks the TRUE position climbs.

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
_IRIS_USD = (
    "/home/hs293go/python-scripts/PegasusSimulator/extensions/pegasus.simulator/"
    "pegasus/simulator/assets/Robots/Iris/iris.usd"
)
_PX4_DIR = "/home/hs293go/src/PX4-Autopilot"

# Iris rotor geometry: the iris USD's MEASURED rotor-link (x, y) offsets [m], in USD
# rotor0-3 order (front-right, back-left, front-left, back-right = PX4 CA_ROTOR order ->
# motor_order identity). PX4 CA_ROTOR assumes ~0.1515/0.245 arms; the USD's are ~2 cm
# shorter, and force-at-links uses the USD positions for roll/pitch. Used for the yaw
# couple + the rotor-order assert (must match what the vehicle reads from the links).
_IRIS_ROTOR_X = (0.1376, -0.125, 0.1383, -0.1245)  # FLU forward
_IRIS_ROTOR_Y = (-0.2067, 0.2187, 0.2032, -0.222)  # FLU left
_IRIS_YAW_SIGNS = (1.0, 1.0, -1.0, -1.0)  # PX4 CA_ROTOR KM sign (diagonal-pair spin)
_IRIS_KAPPA = 0.05  # = PX4 CA_ROTOR KM magnitude
_IRIS_DRAG = (0.5, 0.3, 0.0)  # PegasusSim iris LinearDrag (FLU body): damp x,y; no z

parser = argparse.ArgumentParser(description="PX4 SITL flies the Isaac drone (HIL)")
parser.add_argument("--usd", default=_IRIS_USD, help="multirotor USD (default: iris)")
parser.add_argument("--px4_dir", default=_PX4_DIR)
parser.add_argument("--steps", type=int, default=4000, help="lockstep steps (16 s)")
parser.add_argument("--arm_at", type=int, default=1000, help="step to arm + takeoff")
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
from pymavlink import mavutil  # noqa: E402
import torch  # noqa: E402

from isaacflight import (  # noqa: E402
    Imu,
    ImuNoiseConfig,
    LocalPosition,
    LocalPositionNoiseConfig,
    Quadrotor,
    conversions,
    so3,
)
from isaacflight.examples._scene import add_ground_and_lighting  # noqa: E402
from isaacflight.lab.vehicle import ArticulationVehicle  # noqa: E402
from isaacflight.mavlink import px4_commands  # noqa: E402
from isaacflight.mavlink.hil import GeodeticHome, HilCodec  # noqa: E402
from isaacflight.mavlink.lockstep import (  # noqa: E402
    LockstepSession,
    LockstepTimeoutError,
)
from isaacflight.mavlink.px4_backend import Px4Backend  # noqa: E402
from isaacflight.mavlink.px4_process import Px4Process  # noqa: E402
from isaacflight.mavlink.runner import Px4LockstepRunner  # noqa: E402
from isaacflight.mavlink.transport import MavutilTransport  # noqa: E402
from isaacflight.motor import InstantMotor  # noqa: E402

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
cmd = None
try:
    robot = _build_robot(spawn_z=0.15)  # near ground -> PX4 takes off
    _add_ground_pad()  # real collider: the iris rests on the ground (no soft spring)
    sim.reset()
    n = robot.num_instances
    # The iris USD has none_iris's native mass + inertia -- no override; force-at-links
    # forms roll/pitch from the USD's own rotor links (docs/FORCE_MODEL.md).
    mass = float(robot.root_physx_view.get_masses().sum(dim=-1)[0])
    # Hover at PX4 throttle ~0.5 (MPC_THR_HOVER): 4 * 0.5 * max = m*g -> max = m*g/2.
    max_thrust = mass * 9.81 / 2.0
    quad = Quadrotor(
        rotor_x=_IRIS_ROTOR_X,
        rotor_y=_IRIS_ROTOR_Y,
        yaw_signs=_IRIS_YAW_SIGNS,
        kappa=_IRIS_KAPPA,
        motor=InstantMotor(max_thrust),
    ).to(args.device)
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
    cmd = mavutil.mavlink_connection("udpin:localhost:14540")  # arm/takeoff link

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
    spin_dir = torch.tensor(_IRIS_YAW_SIGNS[: len(rotor_joint_ids)], device=args.device)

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

    runner = Px4LockstepRunner(
        vehicle=veh,
        airframe=quad,
        sensors=[imu, gps],
        backend=backend,
        step_physics=step_physics,
        dt=_DT,
        external_wrench=external_wrench,
    )
    log(f"waiting for PX4 heartbeat: {runner.start(timeout=30.0)}")
    cmd.wait_heartbeat(timeout=10)
    # PX4 SITL defaults to system id 1; fall back to it if no cmd-link heartbeat.
    tgt_sys = cmd.target_system or 1
    tgt_comp = cmd.target_component or 1
    log(f"cmd link: PX4 sys={tgt_sys} comp={tgt_comp}")

    def send_cmd(command, params) -> None:
        """Send a COMMAND_LONG (`params` is the 7-float list from `px4_commands`)."""
        cmd.mav.command_long_send(tgt_sys, tgt_comp, command, 0, *params)

    armed = False
    takeoff_sent = False
    arm_step = args.steps  # step the craft last armed; takeoff fires ~1 s after
    max_alt = 0.0
    px4_alt = 0.0  # PX4's EKF height estimate (up [m]); LOCAL_POSITION_NED is z-down
    px4_vz = 0.0  # PX4's EKF vertical velocity estimate (up [m/s])
    acks = []
    seen_status: set = set()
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

        while (m := cmd.recv_match(blocking=False)) is not None:
            mtype = m.get_type()
            if mtype == "HEARTBEAT":
                _arm = mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
                now_armed = bool(m.base_mode & _arm)
                if now_armed and not armed:  # just armed -> start the post-arm wait
                    arm_step = k
                if armed and not now_armed:  # disarmed -> re-send takeoff next arm
                    takeoff_sent = False
                armed = now_armed
            elif mtype == "COMMAND_ACK":
                acks.append((m.command, m.result))
            elif mtype == "LOCAL_POSITION_NED":  # PX4's EKF estimate (NED -> up)
                px4_alt = -float(m.z)
                px4_vz = -float(m.vz)
            elif mtype == "STATUSTEXT":  # PX4's preflight-failure reasons
                txt = m.text.strip() if isinstance(m.text, str) else m.text
                if txt and txt not in seen_status:
                    seen_status.add(txt)
                    log(f"STATUS: {txt}")

        if k % 100 == 0:  # present ourselves as a GCS -- PX4 blocks arming with no
            cmd.mav.heartbeat_send(  # control source (no RC, no GCS heartbeat)
                mavutil.mavlink.MAV_TYPE_GCS,
                mavutil.mavlink.MAV_AUTOPILOT_INVALID,
                0,
                0,
                0,
            )

        # Arm is TEMPORARILY_REJECTED until the EKF settles, so re-issue mode + arm
        # every 50 steps until it takes; once armed, command the takeoff once.
        if k >= args.arm_at and not armed and k % 50 == 0:
            send_cmd(*px4_commands.auto_takeoff_mode())
            send_cmd(*px4_commands.arm())
        if armed and not takeoff_sent and k >= arm_step + 25:  # just after arming
            # NAV_TAKEOFF with the CURRENT lat/lon (not 0,0 null island) + AMSL alt.
            send_cmd(*px4_commands.nav_takeoff(home, 2.5))
            takeoff_sent = True
            log(f"ARMED at k={k} -> takeoff commanded")
        if k % 250 == 0 and k >= args.arm_at:
            st = veh.read_state()
            p = st.position[0].tolist()
            v = st.linear_velocity[0].tolist()
            euler = conversions.quat_xyzw_to_euler_xyz(st.attitude[0]).tolist()
            rpy = [x * 57.3 for x in euler]
            ctl = backend.last_controls or []
            thr = [round(c, 2) for c in ctl[:4]]
            log(
                f"k={k} armed={armed} "
                f"pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) "
                f"vel=({v[0]:+.2f},{v[1]:+.2f},{v[2]:+.2f}) "
                f"rpy=({rpy[0]:+.1f},{rpy[1]:+.1f},{rpy[2]:+.1f}) thr={thr} "
                f"px4=(z{px4_alt:+.2f},vz{px4_vz:+.2f})"  # EKF estimate vs true z/vz
            )

    ok = max_alt > 0.6
    log(f"max_alt={max_alt:.2f} armed_seen={armed} acks={acks}")
    log(f"[{'OK' if ok else 'FAIL'}] PX4-flown takeoff climbed (>0.6 m)={ok}")
except Exception as e:
    import traceback

    log("[FAIL] " + repr(e))
    lines.append(traceback.format_exc())
    Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
finally:
    px4.kill()
    if transport is not None:
        transport.close()
    if cmd is not None:
        cmd.close()

print("\n".join(lines), flush=True)
sim_app.close()
