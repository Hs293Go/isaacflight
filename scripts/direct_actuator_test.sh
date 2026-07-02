#!/usr/bin/env bash
# End-to-end direct-actuator SITL test: the isaacflight PASSIVE harness (Isaac + PX4 +
# MicroXRCEAgent, real-time HIL, no internal commander) flown by an EXTERNAL controller over
# uXRCE-DDS -- the faithful sim2real loop.
#
#   harness:     PX4 SITL(none_iris) <-HIL(4560)-> Isaac    (this repo, uv venv)
#   controller:  PX4 <-uXRCE-DDS(8888)-> your ROS2 node     (streams ActuatorMotors)
#
# The controller closes the loop (attitude/rate/allocation) and streams ActuatorMotors
# (direct_actuator); PX4 gates them (arm/saturate) and echoes them to Isaac over HIL.
# PASS = PX4 armed + the craft SETTLES near the setpoint (not just climbs past it).
#
# The controller, its setpoint stream, ROS setup, and param file are OVERRIDABLE env vars;
# the defaults are apl20 (~/lidar_ws/src/apl20 -- the reference direct-actuator controller),
# whose tune lives WITH apl20, not in this repo. Point them at any node:
#   CONTROLLER_CMD='ros2 run my_pkg my_node' \
#   SETPOINT_CMD='ros2 topic pub ...' \
#   scripts/direct_actuator_test.sh [STEPS] [ALT_m]
#
# `set -m` puts each background job in its own process group. Teardown is ALL SIGKILL, by
# group AND by name: the harness does not self-clean on a signal, and its subprocesses escape
# the job groups -- `uv run` reparents the python (which hosts Isaac in-process) into its own
# group, and PX4 orphans to init. A leaked PX4 on 4560 or a leaked Isaac on the GPU poisons
# the next run, so we reap every escapee by name directly.
set -uo pipefail
set -m

IF_DIR="$HOME/python-scripts/isaacflight"
HARNESS_OUT=/tmp/isaacflight_sitl_launch.txt
HARNESS_LOG=/tmp/da_harness.log
CTL_LOG=/tmp/da_controller.log
SP_LOG=/tmp/da_setpoint.log

STEPS="${1:-20000}"        # ~90 s wall at the harness's real-time factor
ALT="${2:-2.0}"            # hover setpoint [m, ENU up]
TOL="${TOL:-0.75}"         # PASS tolerance around the setpoint [m]

# The external controller -- overridable; defaults to apl20 (the reference node). apl20's
# defaults target the gz_x500; the iris (TWR 2) hovers at ~0.5 collective, not the x500's
# 0.70, so its tune is passed as typed doubles via --params-file (the launch file passes
# hover_thrust as a string that silently fails to override the double param). x500 vs iris
# arm geometry + KM are ~identical, so the allocator + inner loops carry over unchanged.
ROS_SETUP="${ROS_SETUP:-source /opt/ros/humble/setup.bash && source $HOME/lidar_ws/install/setup.bash}"
PARAMS="${PARAMS:-$IF_DIR/scripts/apl20_iris.yaml}"   # apl20's tune; keep it with apl20
CONTROLLER_CMD="${CONTROLLER_CMD:-ros2 run apl20_ros autopilot_node --ros-args --params-file '$PARAMS'}"
CONTROLLER_PAT="${CONTROLLER_PAT:-autopilot_node}"    # process name to reap in teardown
SETPOINT_CMD="${SETPOINT_CMD:-ros2 topic pub -r 50 /autopilot/setpoint_position/local geometry_msgs/msg/PoseStamped '{header: {frame_id: map}, pose: {position: {z: $ALT}, orientation: {w: 1.0}}}'}"

HARNESS_PID=""; CTL_PID=""; SP_PID=""
cleanup() {
  echo "--- teardown ---"
  for pgid in "$SP_PID" "$CTL_PID" "$HARNESS_PID"; do
    [ -n "$pgid" ] && kill -9 -- "-$pgid" 2>/dev/null   # the job groups
  done
  # escapees the group-kill misses (SIGKILL by name -- SIGINT is worse: it truncated this
  # shell AND left PX4 + Isaac alive, the harness having no signal cleanup):
  pkill -9 -f 'examples.sitl_launch'     2>/dev/null    # harness python -> reaps in-process Isaac
  pkill -9 -f 'px4_sitl_default/bin/px4' 2>/dev/null    # HIL PX4 -> frees tcp:4560
  pkill -9 -f 'MicroXRCEAgent'           2>/dev/null
  [ -n "$CONTROLLER_PAT" ] && pkill -9 -f "$CONTROLLER_PAT" 2>/dev/null  # the external node
  sleep 2
}
trap cleanup EXIT
rm -f "$HARNESS_OUT" "$HARNESS_LOG" "$CTL_LOG" "$SP_LOG"

echo "=== 1) harness (Isaac + PX4 + Agent, real-time HIL) ==="
( cd "$IF_DIR" && exec env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES \
    uv run --group isaaclab --group sitl \
    python -m isaacflight.examples.sitl_launch --headless --agent --steps "$STEPS" \
    > "$HARNESS_LOG" 2>&1 ) &
HARNESS_PID=$!
for _ in $(seq 1 90); do
  grep -q "PASSIVE harness running" "$HARNESS_OUT" 2>/dev/null && break
  grep -qiE "Traceback|CUDA error" "$HARNESS_LOG" 2>/dev/null && { echo "harness boot FAILED"; tail -5 "$HARNESS_LOG"; exit 1; }
  sleep 2
done
grep -q "PASSIVE harness running" "$HARNESS_OUT" || { echo "harness never came up"; tail -8 "$HARNESS_LOG"; exit 1; }
echo "harness up."

echo "=== 2) external controller: $CONTROLLER_CMD ==="
( exec bash -c "$ROS_SETUP && exec $CONTROLLER_CMD" > "$CTL_LOG" 2>&1 ) &
CTL_PID=$!
sleep 6   # join DDS + start receiving PX4 odometry/status

echo "=== 3) stream the setpoint (ENU z=$ALT, ~50 Hz -> arms after ~4 s) ==="
( exec bash -c "$ROS_SETUP && exec $SETPOINT_CMD" > "$SP_LOG" 2>&1 ) &
SP_PID=$!

echo "=== 4) watch for armed + climb (~40 s of flight) ==="
for _ in $(seq 1 20); do
  sleep 2
  last=$(grep -E "^\[sitl_launch\] k=" "$HARNESS_OUT" 2>/dev/null | tail -1)
  [ -n "$last" ] && echo "  ${last#\[sitl_launch\] }"
done

echo "=== verdict ==="
echo "--- controller status ---"
tail -6 "$CTL_LOG" 2>/dev/null
armed_seen=0; grep -q "armed=True" "$HARNESS_OUT" 2>/dev/null && armed_seen=1
# Altitudes of the armed samples, in order -> max overshoot + settled (tail mean). PASS =
# armed AND the craft SETTLES within TOL of the setpoint (a mere climb-past no longer passes).
grep "armed=True" "$HARNESS_OUT" 2>/dev/null \
  | grep -oE 'pos=\([+-][0-9.]+,[+-][0-9.]+,[+-][0-9.]+\)' \
  | sed -E 's/.*,([+-][0-9.]+)\)/\1/' \
  | awk -v a="$armed_seen" -v t="$ALT" -v tol="$TOL" '
      NF { z[++n]=$1; if (n==1 || $1>mx) mx=$1 }
      END {
        k=(n<6?n:6); s=0; for (i=n-k+1;i<=n;i++) s+=z[i]; settled=(n?s/k:0)
        d=settled-t; if (d<0) d=-d
        ok=(a==1 && n>0 && d<=tol)
        printf "armed=%d  samples=%d  max_alt=%.2f  settled_alt=%.2f  (setpoint %.1f, tol %.2f)\n", a, n, mx, settled, t, tol
        printf "[%s] external controller hovers the iris near setpoint via ActuatorMotors\n", (ok?"OK":"FAIL")
        exit (ok?0:1)
      }'
