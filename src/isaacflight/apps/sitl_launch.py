"""SITL launch: an interactive passive PX4+Isaac rig you fly from OUTSIDE.

The `isaacflight-sitl-launch` console command. Unlike the scripted examples (each ends
with a verdict), this is INTERACTIVE: it boots Isaac + PX4, runs the passive
Isaac <-HIL-> PX4 plant loop, and RUNS UNTIL YOU STOP IT (Ctrl-C, or close the Isaac
window) -- there is no pass/fail. You fly PX4 from OUTSIDE:

    ROS2 node  <--uXRCE-DDS (Agent, udp 8888)-->  PX4 SITL  <--HIL (tcp 4560)-->  Isaac

...or from QGroundControl over PX4's MAVLink GCS link. This is the sim2real seam: the
same external controller flies SITL here and real hardware unchanged
(docs/sitl_integration.md).

Two departures from the lockstep examples, both required for DDS offboard under HIL: the
HIL backend is REAL-TIME (non-blocking `poll`, no lockstep), so a PX4 cycle stalled on a
DDS mode switch can't deadlock the sim; and the loop is paced to wall-clock so PX4's
sim-time tracks the ROS node's. It sets the DDS-under-HIL PX4 params (UXRCE_DDS_SYNCT=0,
COM_DISARM_*=0) and can launch the Micro XRCE-DDS Agent for you (`--agent`).

    # boots PX4 + the Agent, then idles the plant loop (windowed; --headless to hide):
    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
        isaacflight-sitl-launch --agent
    # then fly PX4 from your external controller, e.g. a ROS2 direct-actuator node.
"""

import argparse


def main() -> int:
    """Boot the passive rig, launch PX4 (+ Agent), run until stopped (Ctrl-C)."""
    from isaaclab.app import AppLauncher

    from isaacflight.mavlink.px4_process import DEFAULT_PX4_DIR

    parser = argparse.ArgumentParser(description="Interactive passive PX4+Isaac rig")
    parser.add_argument("--usd", default=None, help="override the airframe spec's USD")
    parser.add_argument("--px4_dir", default=DEFAULT_PX4_DIR)
    parser.add_argument(
        "--steps", type=int, default=0, help="optional step cap (0 = run until stopped)"
    )
    parser.add_argument("--agent", action="store_true", help="launch the Agent too")
    parser.add_argument("--agent_port", type=int, default=8888, help="Agent UDP port")
    parser.add_argument(
        "--no_params", action="store_true", help="skip auto-set of PX4 params"
    )
    parser.add_argument(
        "--px4_terminal", action="store_true", help="run PX4 in a new terminal window"
    )
    parser.add_argument(
        "--hil_rate",
        type=float,
        default=200.0,
        help="HIL/physics rate [Hz]; 200 holds rtf~1 (250 drifts on modest GPUs)",
    )
    parser.add_argument("--px4_log", default="/tmp/px4_sitl_launch.log")  # noqa: S108
    parser.add_argument("--agent_log", default="/tmp/xrce_agent.log")  # noqa: S108
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()

    app_launcher = AppLauncher(args)
    sim_app = app_launcher.app

    import time

    from isaacflight.examples import _sitl
    from isaacflight.mavlink.command_link import (
        PARAM_INT32,
        PARAM_REAL32,
        Px4CommandLink,
    )
    from isaacflight.mavlink.lockstep import LockstepTimeoutError
    from isaacflight.mavlink.px4_process import Px4Process
    from isaacflight.mavlink.runner import Px4LockstepRunner
    from isaacflight.mavlink.transport import MavutilTransport
    from isaacflight.mavlink.xrce_agent import XrceAgent

    if args.hil_rate:
        _sitl.DT = 1.0 / args.hil_rate  # patch before make_sim reads it (physics + HIL)

    def log(msg: str) -> None:
        """Flushed console line (reaches the terminal under AppLauncher)."""
        print(f"[sitl_launch] {msg}", flush=True)

    # The DDS-offboard-under-HIL PX4 params. UXRCE_DDS_SYNCT=0 is the key one: PX4 runs
    # sim-time but a ROS2 node stamps wall-clock; re-stamping the setpoint reads stale
    # and PX4 refuses OFFBOARD. COM_DISARM_* disable the auto-disarm; they are FLOAT
    # params (seconds), so they MUST be sent as REAL32 or PX4 rejects the set.
    harness_params = (
        ("UXRCE_DDS_SYNCT", 0, PARAM_INT32),
        ("COM_DISARM_LAND", 0.0, PARAM_REAL32),
        ("COM_DISARM_PRFLT", 0.0, PARAM_REAL32),
    )

    sim = _sitl.make_sim(args.device)
    px4 = Px4Process(args.px4_dir, model="none_iris")
    agent = XrceAgent(port=args.agent_port) if args.agent else None
    transport = None
    cmd_transport = None
    rc = 0
    try:
        rig = _sitl.build_iris_rig(sim, device=args.device, usd=args.usd, realtime=True)
        transport = rig.transport
        log(
            f"booted: iris mass={rig.mass:.3f} kg, "
            f"per-rotor max_thrust={rig.max_thrust:.3f} N (TWR 2)"
        )
        px4.launch(log_path=args.px4_log, terminal=args.px4_terminal)
        if agent is not None:
            agent.launch(log_path=args.agent_log)
            log(f"MicroXRCEAgent up on udp:{args.agent_port}")
        cmd_transport = MavutilTransport("udpin:localhost:14540")  # param-set + status
        cmd = Px4CommandLink(cmd_transport)
        # No commander: PX4 is flown by an EXTERNAL controller. The runner just runs the
        # plant loop; the real-time backend never blocks, so DDS traffic stalling a PX4
        # cycle can't deadlock us.
        runner = Px4LockstepRunner(
            vehicle=rig.vehicle,
            airframe=rig.airframe,
            sensors=[rig.imu, rig.gps],
            backend=rig.backend,
            step_physics=rig.step_physics,
            dt=_sitl.DT,
            external_wrench=rig.external_wrench,
        )
        if not runner.start(timeout=30.0):
            log("PX4 never connected (no heartbeat) -- exiting")
            rc = 1
        else:
            cmd.wait_heartbeat(timeout=10)
            log(f"cmd link: PX4 sys={cmd.target_system} comp={cmd.target_component}")
            if not args.no_params:
                for name, value, ptype in harness_params:
                    cmd.set_param(name, value, param_type=ptype)
                shown = {name: value for name, value, _ in harness_params}
                log(f"set PX4 params {shown} (persist with `param save`)")
            log(
                "PASSIVE harness running -- fly PX4 from QGroundControl or a ROS2 node "
                "now (Ctrl-C to stop)"
            )
            k = 0
            drift_warned = False
            t0 = time.perf_counter()
            while sim_app.is_running():
                if args.steps and k >= args.steps:
                    break
                try:
                    runner.step()
                except LockstepTimeoutError as e:  # unexpected in real-time mode
                    log(f"lockstep timeout: {e}")
                    break
                # Pump the GCS link at ~25 Hz, not every 250 Hz step: the heartbeat only
                # needs ~1 Hz and the telemetry recv+parse otherwise steals step budget.
                if k % 10 == 0:
                    cmd.pump()
                target = t0 + (k + 1) * _sitl.DT  # pace to wall-clock
                slack = target - time.perf_counter()
                if slack > 0:
                    time.sleep(slack)
                if k % 250 == 0:
                    st = rig.vehicle.read_state()
                    p = st.position[0].tolist()
                    thr = [round(c, 2) for c in (rig.backend.last_controls or [])[:4]]
                    elapsed = time.perf_counter() - t0
                    rtf = (k * _sitl.DT) / max(1e-6, elapsed)
                    drift = elapsed - k * _sitl.DT  # wall - sim; grows while rtf < 1
                    log(
                        f"k={k} armed={cmd.armed} rtf={rtf:.2f} "
                        f"drift={drift:+.2f}s "
                        f"pos=({p[0]:+.2f},{p[1]:+.2f},{p[2]:+.2f}) controls[:4]={thr}"
                    )
                    # PX4 runs sim-time; a wall-clock DDS controller sees this
                    # drift as a growing setpoint skew that excursions the craft
                    # past ~1-2 s. Warn once so a silent rtf<1 isn't a mystery.
                    if drift > 0.5 and not drift_warned:
                        log(
                            "WARNING: sim-time is >0.5s behind wall-clock (rtf<1). "
                            "An external wall-clock (DDS offboard) controller sees a "
                            "growing setpoint skew -> position excursions. Lower the "
                            "HIL rate, reduce load, or run the controller on sim-time."
                        )
                        drift_warned = True
                k += 1
    except KeyboardInterrupt:
        log("interrupted -- shutting down")
    except Exception as e:
        import traceback

        log("[error] " + repr(e))
        log(traceback.format_exc())
        rc = 1
    finally:
        if agent is not None:
            agent.kill()
        px4.kill()
        if transport is not None:
            transport.close()
        if cmd_transport is not None:
            cmd_transport.close()
    sim_app.close()
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
