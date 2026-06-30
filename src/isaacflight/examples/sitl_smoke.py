"""Live PX4 SITL wire smoke: does the lockstep round-trip establish against real PX4?

Unlike the other examples this boots NO Isaac -- it's the pure-MAVLink SITL stack
(`isaacflight.mavlink`) talking to a real PX4 (`~/src/PX4-Autopilot`), with synthetic
hover sensors standing in for the vehicle. It launches PX4 (model `none_iris` = external
MAVLink simulator), listens on tcpin:4560 (PX4 dials in), feeds HIL_SENSOR/HIL_GPS, and
checks we receive HIL_ACTUATOR_CONTROLS back -- verifying the codec + transport + the
lockstep FSM + the process launcher against real PX4, without the Isaac+vehicle layer.

VALIDATED: with the lockstep warmup fix it reaches `[OK] lockstep round-trip
established` (heartbeat + actuator stream). The craft is disarmed (controls 0) -- full
arm/takeoff flight + the Isaac-vehicle integration (Px4LockstepRunner) come next.

    env -u PYTHONPATH uv run --group sitl python -m isaacflight.examples.sitl_smoke
"""

import argparse
import pathlib
import time
import traceback

from isaacflight.mavlink.hil import GeodeticHome, HilCodec
from isaacflight.mavlink.lockstep import LockstepSession, LockstepTimeoutError
from isaacflight.mavlink.px4_process import Px4Process
from isaacflight.mavlink.transport import MavutilTransport

parser = argparse.ArgumentParser(description="PX4 SITL lockstep wire smoke (no Isaac)")
parser.add_argument("--px4_dir", default="/home/hs293go/src/PX4-Autopilot")
parser.add_argument("--model", default="none_iris", help="PX4_SIM_MODEL (ext-sim quad)")
parser.add_argument("--port", type=int, default=4560)
parser.add_argument("--steps", type=int, default=400)
parser.add_argument("--out", default="/tmp/isaacflight_sitl_smoke.txt")  # noqa: S108
args = parser.parse_args()

_G = 9.81
home = GeodeticHome()
codec = HilCodec()

# We are the server; PX4's simulator_mavlink dials in. Retry the bind to tolerate a
# prior run's TIME_WAIT on the port.
transport = None
for _attempt in range(45):
    try:
        transport = MavutilTransport(f"tcpin:localhost:{args.port}")
        break
    except OSError:
        time.sleep(2)
if transport is None:
    raise RuntimeError(f"could not bind tcpin:{args.port}")

session = LockstepSession(codec, transport, timeout=3.0)
px4 = Px4Process(args.px4_dir, model=args.model)
lines = []
try:
    px4.launch()
    lines.append(f"px4 launched: running={px4.running} model={args.model}")
    got_hb = session.wait_heartbeat(timeout=40.0)
    lines.append(f"heartbeat received={got_hb}")

    n_actuator = 0
    last = None
    if got_hb:
        for k in range(args.steps):
            t_us = (k + 1) * 4000  # non-zero monotonic clock (PX4 rejects timestamp 0)
            lat, lon, alt = home.enu_to_geodetic(0.0, 0.0, 0.0)
            try:
                controls = session.exchange(
                    t_us,
                    accel_frd=(0.0, 0.0, -_G),  # at rest level: accel reads -g on FRD-z
                    gyro_frd=(0.0, 0.0, 0.0),
                    mag_frd=(0.21, 0.0, 0.43),
                    baro=(1013.25, 0.0, 15.0),
                    gps=(lat, lon, alt, (0.0, 0.0, 0.0)),
                )
            except LockstepTimeoutError as e:
                lines.append(f"step {k}: TIMEOUT {e}")
                break
            if controls is not None:  # None during warmup
                n_actuator += 1
                last = controls[:4]
                if n_actuator >= 50:
                    break
    ok = got_hb and n_actuator > 0
    lines.append(f"actuator messages received={n_actuator} armed={session.armed}")
    lines.append(f"last controls[:4]={last}")
    lines.append(f"[{'OK' if ok else 'FAIL'}] lockstep round-trip established={ok}")
except Exception as e:
    lines += ["[FAIL] " + repr(e), traceback.format_exc()]
finally:
    px4.kill()
    transport.close()

print("\n".join(lines), flush=True)
with pathlib.Path(args.out).open("w", encoding="utf-8") as f:
    f.write("\n".join(lines) + "\n")
