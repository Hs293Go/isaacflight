"""SITL launch: a passive real-time PX4+Isaac rig an EXTERNAL ROS2 controller flies.

Unlike the other SITL examples (which command PX4 themselves), this one is a *passive*
harness: it runs the Isaac <-HIL-> PX4 plant loop and nothing else, so an external ROS2
node drives PX4 over uXRCE-DDS -- the faithful sim2real setup, where the same node flies
SITL here and a real drone on hardware (see docs/DIRECT_ACTUATOR.md).

    ROS2 node  <--uXRCE-DDS (Agent, udp 8888)-->  PX4 SITL  <--HIL (tcp 4560)-->  Isaac

Two departures from the lockstep examples, both required for DDS offboard under HIL:
  * the HIL backend is REAL-TIME (non-blocking `poll`; `enable_lockstep`-off):
    a PX4 cycle stalled while it services a DDS mode switch can't deadlock the sim.
  * the loop is paced to wall-clock so PX4's sim-time tracks the ROS node's wall-clock.
It also sets the PX4 params the DDS-offboard-under-HIL path needs (`UXRCE_DDS_SYNCT=0`,
`COM_DISARM_*=0`) and can launch the Micro XRCE-DDS Agent for you (`--agent`).

    # 1) this harness (launches PX4 + Agent, then idles the plant loop):
    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
        python -m isaacflight.examples.sitl_launch --headless --agent
    # 2) an external ROS2 controller, e.g. Pegasus's direct-actuator test node:
    ros2 run px4_direct_actuator_test direct_actuator_test \
        --ros-args -p motor_value:=0.6
"""

import argparse

from isaaclab.app import AppLauncher

from isaacflight.mavlink.px4_process import DEFAULT_PX4_DIR

parser = argparse.ArgumentParser(
    description="Passive PX4+Isaac harness for a ROS2 pilot"
)
parser.add_argument("--usd", default=None, help="override the airframe spec's USD")
parser.add_argument("--px4_dir", default=DEFAULT_PX4_DIR)
parser.add_argument("--steps", type=int, default=0, help="lockstep steps (0=auto-size)")
parser.add_argument("--agent", action="store_true", help="launch MicroXRCEAgent too")
parser.add_argument("--agent_port", type=int, default=8888, help="uXRCE-DDS UDP port")
parser.add_argument(
    "--no_params", action="store_true", help="skip auto-set of PX4 params"
)
parser.add_argument("--out", default="/tmp/isaacflight_sitl_launch.txt")  # noqa: S108
parser.add_argument("--px4_log", default="/tmp/px4_sitl_launch.log")  # noqa: S108
parser.add_argument("--agent_log", default="/tmp/xrce_agent.log")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

import time  # noqa: E402

from isaacflight.examples import _sitl  # noqa: E402
from isaacflight.mavlink.command_link import Px4CommandLink  # noqa: E402
from isaacflight.mavlink.lockstep import LockstepTimeoutError  # noqa: E402
from isaacflight.mavlink.px4_process import Px4Process  # noqa: E402
from isaacflight.mavlink.runner import Px4LockstepRunner  # noqa: E402
from isaacflight.mavlink.transport import MavutilTransport  # noqa: E402
from isaacflight.mavlink.xrce_agent import XrceAgent  # noqa: E402

# The DDS-offboard-under-HIL PX4 params (docs/DIRECT_ACTUATOR.md). UXRCE_DDS_SYNCT=0 is
# the key one: PX4 SITL runs sim-time but a ROS2 node stamps wall-clock; re-stamping ON
# the offboard setpoint reads stale and PX4 refuses OFFBOARD. COM_DISARM_* stop the
# ground-test auto-disarm. They persist after `param save`, so this is a one-time apply.
_HARNESS_PARAMS = {"UXRCE_DDS_SYNCT": 0, "COM_DISARM_LAND": 0, "COM_DISARM_PRFLT": 0}

log = _sitl.SitlLog(args.out, "sitl_launch")
steps = _sitl.resolve_steps(
    log, args.steps, 30000, "passive harness (start your ROS node)"
)
sim = _sitl.make_sim(args.device)
px4 = Px4Process(args.px4_dir, model="none_iris")
agent = XrceAgent(port=args.agent_port) if args.agent else None
transport = None
cmd_transport = None
try:
    rig = _sitl.build_iris_rig(sim, device=args.device, usd=args.usd, realtime=True)
    transport = rig.transport
    log(
        f"booted: iris mass={rig.mass:.3f} kg, "
        f"per-rotor max_thrust={rig.max_thrust:.3f} N (TWR 2)"
    )
    px4.launch(log_path=args.px4_log)
    if agent is not None:
        agent.launch(log_path=args.agent_log)
        log(f"MicroXRCEAgent up on udp:{args.agent_port}")

    cmd_transport = MavutilTransport("udpin:localhost:14540")  # param-set + status only
    cmd = Px4CommandLink(cmd_transport)

    # No commander: PX4 is flown by an EXTERNAL ROS2 node over DDS. The runner just runs
    # the plant loop (sensors -> PX4 -> actuators -> Isaac); the real-time backend never
    # blocks, so DDS traffic stalling a PX4 cycle can't deadlock us.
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
    cmd.wait_heartbeat(timeout=10)
    log(f"cmd link: PX4 sys={cmd.target_system} comp={cmd.target_component}")
    if not args.no_params:
        for name, value in _HARNESS_PARAMS.items():
            cmd.set_param(name, value)
        log(f"set PX4 params {_HARNESS_PARAMS} (persist with `param save` in pxh)")

    log("PASSIVE harness running -- fly PX4 from your external ROS2 node now")
    max_alt = 0.0
    armed_seen = False
    k = -1
    t0 = time.perf_counter()
    for k in range(steps):
        try:
            runner.step()
        except LockstepTimeoutError as e:  # should not happen in real-time mode
            log(f"step {k}: {e}")
            break
        max_alt = max(max_alt, float(rig.vehicle.read_state().position[0][2]))
        armed_seen = armed_seen or rig.backend.armed
        cmd.pump()  # GCS heartbeat + drain status (nav_state, statustexts)

        # Pace to wall-clock so PX4 sim-time tracks the ROS node's wall-clock.
        target = t0 + (k + 1) * _sitl.DT
        slack = target - time.perf_counter()
        if slack > 0:
            time.sleep(slack)

        if k % 250 == 0:
            st = rig.vehicle.read_state()
            p = st.position[0].tolist()
            ctl = rig.backend.last_controls or []
            thr = [round(c, 2) for c in ctl[:4]]
            rtf = (k * _sitl.DT) / max(
                1e-6, time.perf_counter() - t0
            )  # ~1.0 = real-time
            log(
                f"k={k} armed={rig.backend.armed} rtf={rtf:.2f} "
                f"pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) controls[:4]={thr}"
            )

    ok = k + 1 >= steps  # the harness ran its budget without deadlock/timeout
    log(f"ran {k + 1}/{steps} steps, armed_seen={armed_seen}, max_alt={max_alt:.2f}")
    log(f"[{'OK' if ok else 'FAIL'}] passive harness stable (real-time HIL)")
except Exception as e:
    import traceback

    log("[FAIL] " + repr(e))
    log(traceback.format_exc())
finally:
    if agent is not None:
        agent.kill()
    px4.kill()
    if transport is not None:
        transport.close()
    if cmd_transport is not None:
        cmd_transport.close()

print("\n".join(log.lines), flush=True)
sim_app.close()
