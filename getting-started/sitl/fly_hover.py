"""Getting started with isaac-px4 SITL: PX4 flies the Isaac drone (AUTO.TAKEOFF).

A minimal, out-of-tree consumer that puts a real PX4 autopilot in the loop with an Isaac
Sim drone, through isaacflight's PUBLIC API only -- no `examples._sitl` private rig. PX4
runs its true firmware (EKF2 + position/attitude control + the mixer); Isaac is the
plant it closes its loop around over MAVLink HIL. The script boots Isaac, assembles
the iris HIL rig from public pieces, launches PX4, and arms + AUTO.TAKEOFFs to
`--alt`. Verdict: the true Isaac position climbs past 0.6 m.

Prereqs (README.md): a built PX4-Autopilot (`make px4_sitl_default`, or `--px4_dir`),
`uv sync --group isaaclab --group sitl`, and two free ports 4560 (HIL) + 14540 (GCS).

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
        python -u fly_hover.py --headless
"""

import argparse

from isaaclab.app import AppLauncher

from isaacflight.mavlink.px4_process import DEFAULT_PX4_DIR

parser = argparse.ArgumentParser(description="PX4 SITL flies the Isaac drone")
parser.add_argument("--px4_dir", default=DEFAULT_PX4_DIR, help="built PX4 checkout")
parser.add_argument("--steps", type=int, default=6000, help="lockstep steps")
parser.add_argument("--arm_at", type=int, default=1000, help="step to start arming")
parser.add_argument("--alt", type=float, default=2.5, help="takeoff height [m]")
parser.add_argument("--out", default="/tmp/isaacflight_gs_sitl.txt")
parser.add_argument("--px4_log", default="/tmp/px4_gs_sitl.log")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

# --- everything below imports isaaclab / isaacflight.lab; MUST follow the boot ---
from pathlib import Path  # noqa: E402
import time  # noqa: E402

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
)
from isaacflight.airframe import build_quadrotor, load_airframe  # noqa: E402
from isaacflight.lab.vehicle import ArticulationVehicle  # noqa: E402
from isaacflight.mavlink import px4_commands  # noqa: E402
from isaacflight.mavlink.command_link import Px4CommandLink  # noqa: E402
from isaacflight.mavlink.hil import GeodeticHome, HilCodec  # noqa: E402
from isaacflight.mavlink.lockstep import (  # noqa: E402
    LockstepSession,
    LockstepTimeoutError,
)
from isaacflight.mavlink.px4_backend import Px4Backend  # noqa: E402
from isaacflight.mavlink.px4_process import Px4Process  # noqa: E402
from isaacflight.mavlink.runner import Px4LockstepRunner  # noqa: E402
from isaacflight.mavlink.transport import MavutilTransport  # noqa: E402

DT = 0.004  # 250 Hz -- PX4's lockstep IMU rate

_lines: list[str] = []


def log(msg: str) -> None:
    """Print flushed (reaches the console under AppLauncher) + mirror to the file."""
    _lines.append(msg)
    print(f"[gs_sitl] {msg}", flush=True)
    Path(args.out).write_text("\n".join(_lines) + "\n", encoding="utf-8")


def add_ground_pad(prim_path: str = "/World/Robot", body_name: str = "body") -> None:
    """Give the iris body a thin collision pad so it rests on the ground (USD has none).

    A wide, invisible pad under the body link -- a real collider, so the disarmed
    craft rests dead-still on the ground plane instead of free-falling through it.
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
    xf.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -0.05))
    xf.AddScaleOp().Set(Gf.Vec3f(0.3, 0.3, 0.02))
    UsdPhysics.CollisionAPI.Apply(pad.GetPrim())
    UsdGeom.Imageable(pad.GetPrim()).MakeInvisible()


def bind_hil() -> MavutilTransport:
    """Listen on tcpin:4560 (PX4 dials in); retry past a prior run's TIME_WAIT."""
    for _ in range(45):
        try:
            return MavutilTransport("tcpin:localhost:4560")
        except OSError:
            time.sleep(2)
    raise RuntimeError("could not bind tcpin:4560")


Path(args.out).write_text("", encoding="utf-8")  # fresh result file
px4 = Px4Process(args.px4_dir, model="none_iris")
transport = None
cmd_transport = None
try:
    # --- assemble the iris HIL rig from PUBLIC pieces (examples/_sitl does this) ---
    # The craft is driven by an external-force wrench; PhysX must apply it every solver
    # iteration (default hits only the first sub-step -> noisy accel that corrupts the
    # IMU and makes PX4's vertical loop oscillate).
    sim = SimulationContext(
        SimulationCfg(
            dt=DT,
            device=args.device,
            physx=PhysxCfg(
                enable_external_forces_every_iteration=True,
                min_velocity_iteration_count=1,
            ),
        )
    )
    ground = sim_utils.GroundPlaneCfg(color=None)
    ground.func("/World/ground", ground)
    dome = sim_utils.DomeLightCfg(intensity=1000.0, color=(0.80, 0.85, 0.92))
    dome.func("/World/DomeLight", dome)

    af = load_airframe("iris")  # conf/airframe/iris.yaml: USD + geometry + motor
    robot = Articulation(
        ArticulationCfg(
            prim_path="/World/Robot",
            spawn=sim_utils.UsdFileCfg(usd_path=af.usd),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0.0, 0.0, 0.15), joint_pos={}, joint_vel={}
            ),
            actuators={},
        )
    )
    add_ground_pad()
    sim.reset()

    n = robot.num_instances
    mass = float(robot.root_physx_view.get_masses().sum(dim=-1)[0])
    quad = build_quadrotor(af, num_envs=n, device=args.device, mass=mass)
    # rotor_xy asserts the USD rotor-link order matches our geometry (else a scramble).
    vehicle = ArticulationVehicle(
        robot,
        env_origins=torch.zeros(n, 3, device=args.device),
        dt=DT,
        body_name="body",
        rotor_xy=quad.rotor_offsets,
    )
    # Sensor noise: enough that PX4 doesn't flag held (constant) sensors as stale, small
    # enough for a stable EKF height. Zero the IMU turn-on bias (unobservable tilt).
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
    transport = bind_hil()  # bind BEFORE launching PX4 (PX4 dials into the bound port)
    codec = HilCodec()
    session = LockstepSession(codec, transport, timeout=3.0)
    home = GeodeticHome()
    # motor_order is identity: build_quadrotor lays rotors out in PX4's CA_ROTOR order.
    backend = Px4Backend(
        session, codec, home=home, n_rotors=4, dt=DT, device=args.device
    )

    render_every = max(1, round(1.0 / DT / 30.0))  # decimate rendering to ~30 fps
    phys_step = [0]

    def step_physics() -> None:
        """Push the wrench, advance PhysX one 250 Hz tick, refresh the tensor views."""
        robot.write_data_to_sim()
        phys_step[0] += 1
        sim.step(render=phys_step[0] % render_every == 0)
        robot.update(DT)

    log(f"booted: iris mass={mass:.3f} kg over {n} env(s)")
    px4.launch(log_path=args.px4_log)
    cmd_transport = MavutilTransport("udpin:localhost:14540")  # arm/takeoff link
    cmd = Px4CommandLink(cmd_transport)

    runner = Px4LockstepRunner(
        vehicle=vehicle,
        airframe=quad,
        sensors=[imu, gps],
        backend=backend,
        step_physics=step_physics,
        dt=DT,
    )
    log(f"waiting for PX4 heartbeat: {runner.start(timeout=30.0)}")
    cmd.wait_heartbeat(timeout=10)  # learns PX4's sys/comp (defaults to 1/1)
    log(f"cmd link: PX4 sys={cmd.target_system} comp={cmd.target_component}")

    armed = False
    takeoff_sent = False
    arm_step = args.steps  # step the craft last armed; takeoff fires ~25 steps later
    max_alt = 0.0
    px4_alt = 0.0  # PX4's EKF height estimate (up [m]); LOCAL_POSITION_NED is z-down
    for k in range(args.steps):
        try:
            runner.step()
        except LockstepTimeoutError as e:
            log(f"step {k}: {e}")
            break
        max_alt = max(max_alt, float(vehicle.read_state().position[0][2]))

        # Pump our ~1 Hz GCS heartbeat (PX4 gates arming on a control source) + drain.
        status = cmd.pump()
        now_armed = status.armed
        if now_armed and not armed:  # just armed -> start the post-arm wait
            arm_step = k
        if armed and not now_armed:  # disarmed -> re-send takeoff on the next arm
            takeoff_sent = False
        armed = now_armed
        if status.local_ned is not None:
            px4_alt = -status.local_ned[2]  # NED z-down -> up
        for txt in status.new_statustexts:  # PX4's preflight-failure reasons
            log(f"STATUS: {txt}")
        # Arm is TEMPORARILY_REJECTED until the EKF settles, so re-issue mode + arm
        # every 50 steps until it takes; once armed, command the takeoff once.
        if k >= args.arm_at and not armed and k % 50 == 0:
            cmd.send_command(*px4_commands.auto_takeoff_mode())
            cmd.send_command(*px4_commands.arm())
        if armed and not takeoff_sent and k >= arm_step + 25:
            cmd.send_command(*px4_commands.nav_takeoff(home, args.alt))
            takeoff_sent = True
            log(f"ARMED at k={k} -> takeoff commanded")

        if k % 250 == 0:
            p = vehicle.read_state().position[0].tolist()
            thr = [round(c, 2) for c in (backend.last_controls or [])[:4]]
            log(
                f"k={k} armed={armed} "
                f"pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) "
                f"px4_z={px4_alt:+.2f} thr={thr}"
            )

    ok = max_alt > 0.6
    log(f"max_alt={max_alt:.2f} armed_seen={armed} acks={cmd.acks}")
    log(f"[{'OK' if ok else 'FAIL'}] PX4-flown takeoff climbed (>0.6 m) = {ok}")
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

sim_app.close()
