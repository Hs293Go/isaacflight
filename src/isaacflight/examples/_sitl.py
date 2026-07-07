"""Shared SITL rig for the PX4-HIL examples (hover, waypoint_nav, rate_control).

Boots the iris-on-force-at-links rig IDENTICALLY for all three: PX4's multi-body iris
USD with native mass/inertia, a real ground-collision pad, the HIL backend + IMU/GPS
sensors, and the cosmetic prop spin + body drag. The examples differ only in HOW they
command PX4 (AUTO.TAKEOFF vs offboard position vs body-rate); everything here is
common. Imported AFTER AppLauncher boots -- it imports isaaclab at module load, so the
examples import it from their post-boot (`noqa: E402`) block, not before.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
import time
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation, ArticulationCfg
import isaaclab.sim as sim_utils
from isaaclab.sim import PhysxCfg, SimulationCfg, SimulationContext
import omni.usd
from pxr import Gf, Usd, UsdGeom, UsdPhysics
import torch

from isaacflight import (
    Imu,
    ImuNoiseConfig,
    LocalPosition,
    LocalPositionNoiseConfig,
    so3,
)
from isaacflight.airframe import build_quadrotor, load_airframe
from isaacflight.examples._scene import add_ground_and_lighting
from isaacflight.lab.vehicle import ArticulationVehicle
from isaacflight.mavlink.hil import GeodeticHome, HilCodec
from isaacflight.mavlink.lockstep import LockstepSession
from isaacflight.mavlink.px4_backend import Px4Backend
from isaacflight.mavlink.transport import MavutilTransport

if TYPE_CHECKING:
    from isaacflight.quadrotor import Quadrotor
    from isaacflight.state import State

DT = 0.004  # 250 Hz, PX4's lockstep IMU rate
# The real iris (PegasusSim). Force-at-links applies each rotor's thrust at its rotor
# link, so PhysX forms roll/pitch from the iris's OWN arms + native mass/inertia -- what
# the none_iris gains expect, so NO override (docs/vehicle_abstraction.md).
_IRIS_DRAG = (0.5, 0.3, 0.0)  # PegasusSim iris LinearDrag (FLU body): damp x,y; no z


class SitlLog:
    """Append + flush + mirror to the result file (per-example prefix/path)."""

    def __init__(self, out_path: str, prefix: str):
        """Args: out_path: result file to mirror to; prefix: console tag `[prefix]`."""
        self._out = out_path
        self._prefix = prefix
        self.lines: list[str] = []

    def __call__(self, msg: str) -> None:
        """Log one line: append, flush to console, rewrite the result file."""
        self.lines.append(msg)
        print(f"[{self._prefix}] {msg}", flush=True)
        Path(self._out).write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def resolve_steps(log: SitlLog, steps: int, need: int, mission: str) -> int:
    """Auto-size `--steps` to the mission when unset (<=0), else warn if it's too short.

    `need` is a rough lower bound (arm + climb + the mission's own time). Returns the
    step budget: `need` when --steps was left at 0, else their value -- warned about
    if it looks short, since the loop otherwise just cuts off mid-mission at the budget.
    """
    if steps <= 0:
        log(f"--steps auto-sized to {need} (~{need * DT:.0f} s) for {mission}")
        return need
    if steps < need:
        log(
            f"[WARN] --steps={steps} (~{steps * DT:.0f} s) looks short for {mission} "
            f"(~{need} / {need * DT:.0f} s est. needed); it may cut off mid-mission."
        )
    return steps


def make_sim(device: str) -> SimulationContext:
    """The PhysX config the force-at-links rig needs.

    The craft is driven ENTIRELY by an external-force wrench. With PhysX's default
    `enable_external_forces_every_iteration=False` the force hits only the first solver
    sub-step -> noisy velocities/accels (PhysX warns of exactly this), which corrupt the
    IMU accel + GPS velocity and make PX4's vertical loop oscillate. So apply it every
    iteration + run a velocity iteration (the fix the warning prescribes).
    """
    return SimulationContext(
        SimulationCfg(
            dt=DT,
            device=device,
            physx=PhysxCfg(
                enable_external_forces_every_iteration=True,
                min_velocity_iteration_count=1,
            ),
        )
    )


def bind_hil_transport() -> MavutilTransport:
    """Listen on tcpin:4560 (PX4 dials in); retry past a prior run's TIME_WAIT."""
    for _ in range(45):
        try:
            return MavutilTransport("tcpin:localhost:4560")
        except OSError:
            time.sleep(2)
    raise RuntimeError("could not bind tcpin:4560")


def _build_robot(usd: str, spawn_z: float) -> Articulation:
    """Spawn ground, light, and the free-flyer at `spawn_z`; return its Articulation."""
    cfg = ArticulationCfg(
        prim_path="/World/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=usd),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, spawn_z), joint_pos={}, joint_vel={}
        ),
        actuators={},
    )
    add_ground_and_lighting()
    return Articulation(cfg)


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


@dataclass
class Rig:
    """What an example needs to run a lockstep loop, minus the command strategy."""

    robot: Articulation
    vehicle: ArticulationVehicle
    airframe: Quadrotor
    imu: Imu
    gps: LocalPosition
    backend: Px4Backend
    home: GeodeticHome
    transport: MavutilTransport
    num_envs: int
    mass: float
    max_thrust: float
    step_physics: Callable[[], None]
    external_wrench: Callable[[State], tuple[torch.Tensor, torch.Tensor]]


def build_iris_rig(
    sim: SimulationContext,
    *,
    device: str,
    usd: str | None = None,
    spawn_z: float = 0.15,
    realtime: bool = False,
) -> Rig:
    """Build the full iris HIL rig (Isaac + sensors + backend + prop-spin + drag).

    Binds the HIL transport (tcpin:4560) and creates the backend, so the caller must
    launch PX4 AFTER this returns (PX4 dials into the bound port). The iris USD carries
    none_iris's native mass + inertia -- NO override; force-at-links forms roll/pitch
    from the USD's own rotor links (docs/vehicle_abstraction.md).

    `realtime=True` makes the backend non-blocking (PX4 real-time, no lockstep) -- the
    passive-harness path where an external DDS controller flies PX4; the caller paces
    its own loop to wall-clock. Default (lockstep) suits the self-contained examples.
    """
    af = load_airframe("iris")  # conf/airframe/iris.yaml: USD + geometry + motor
    usd = usd or af.usd
    robot = _build_robot(usd, spawn_z)  # near ground -> PX4 takes off
    _add_ground_pad()  # real collider: the iris rests on the ground (no soft spring)
    sim.reset()
    n = robot.num_instances
    mass = float(robot.root_physx_view.get_masses().sum(dim=-1)[0])
    # Data-driven: geometry + the motor (spec twr=2 -> hover at PX4 throttle ~0.5).
    quad = build_quadrotor(af, num_envs=n, device=device, mass=mass)
    max_thrust = mass * 9.81 / 2.0  # = the spec's twr=2
    # rotor_xy asserts the USD link order matches our CA_ROTOR geometry -- a silent
    # reorder would scramble roll/pitch/yaw.
    veh = ArticulationVehicle(
        robot,
        env_origins=torch.zeros(n, 3, device=device),
        dt=DT,
        body_name="body",
        rotor_xy=quad.rotor_offsets,
    )
    # Sensor noise -- enough that PX4 doesn't flag the held (constant) sensors as stale,
    # but small enough for a STABLE height estimate (the 0.5 m default GPS std fails the
    # EKF height check). Zero the IMU TURN-ON bias: a constant accel/gyro offset the
    # EKF can't observe at hover -> a steady tilt -> the craft drifts (and varies run to
    # run). White noise stays (it's what keeps the sensors from going "stuck").
    imu = Imu(
        num_envs=n,
        device=device,
        noise=ImuNoiseConfig(gyro_turn_on_bias_sigma=0.0, accel_turn_on_bias_sigma=0.0),
    )
    gps = LocalPosition(
        num_envs=n,
        device=device,
        update_rate=10.0,  # real GPS is ~5-10 Hz; 250 Hz HIL_GPS destabilizes EKF2
        noise=LocalPositionNoiseConfig(pos_std=(0.05, 0.05, 0.05)),
    )
    transport = bind_hil_transport()
    codec = HilCodec()
    session = LockstepSession(codec, transport, timeout=3.0)
    home = GeodeticHome()
    # motor_order is identity: our Quadrotor rotors are in PX4's CA_ROTOR order, so PX4
    # motor i drives our rotor i directly.
    backend = Px4Backend(
        session, codec, home=home, n_rotors=4, dt=DT, device=device, realtime=realtime
    )

    # Render only when there is a window. Headless HIL never draws, so skip render AND
    # the cosmetic prop-spin below entirely -- both only steal from the real-time step
    # budget (the SITL loop already runs near rtf=1 at 250 Hz). WINDOWED: decimate to
    # ~30 fps; rendering every physics step starves the lockstep -> jittery sensor
    # cadence -> slow EKF convergence/arming. render=False only skips the draw.
    gui = sim.has_gui()
    render_every = max(1, round(1.0 / DT / 30.0))  # 250 Hz / 30 ~= 8 (windowed only)
    phys_step = [0]
    # Spin the props (the iris rotor joints are passive): drive each at a rate ~ the
    # throttle, counter-rotating (yaw_signs). Cosmetic -- light counter-rotating rotors
    # net ~no gyroscopic torque, so flight is unchanged; force-at-links applies the real
    # thrust at the links separately. Windowed-only -- nothing to see when headless.
    rotor_joint_ids = robot.find_joints(".*")[0]
    spin_dir = torch.tensor(af.yaw_signs[: len(rotor_joint_ids)], device=device)

    def step_physics() -> None:
        """Spin the props (windowed), push the wrench, tick PhysX, refresh views."""
        if gui and rotor_joint_ids:
            ctl = backend.last_controls
            rate = 200.0 * sum(ctl[:4]) / 4.0 if ctl else 0.0  # rad/s ~ mean throttle
            robot.write_joint_velocity_to_sim(
                (rate * spin_dir).unsqueeze(0).expand(n, -1), joint_ids=rotor_joint_ids
            )
        robot.write_data_to_sim()
        phys_step[0] += 1
        sim.step(render=gui and phys_step[0] % render_every == 0)
        robot.update(DT)

    zero3 = torch.zeros(n, 3, device=device)
    drag_coeff = torch.tensor(_IRIS_DRAG, device=device)  # body-frame linear drag

    def external_wrench(state: State) -> tuple[torch.Tensor, torch.Tensor]:
        """Pegasus iris body-frame linear drag (damps the horizontal creep it carries).

        `-diag(dx,dy,dz) @ v_body`; the ground is a real collider, not a force.
        """
        att_inv = so3.quat_conjugate(state.attitude)
        v_body = so3.quat_rotate(att_inv, state.linear_velocity)
        return -v_body * drag_coeff, zero3

    return Rig(
        robot=robot,
        vehicle=veh,
        airframe=quad,
        imu=imu,
        gps=gps,
        backend=backend,
        home=home,
        transport=transport,
        num_envs=n,
        mass=mass,
        max_thrust=max_thrust,
        step_physics=step_physics,
        external_wrench=external_wrench,
    )
