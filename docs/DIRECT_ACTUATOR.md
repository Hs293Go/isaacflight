# P5 — direct-actuator control over uXRCE-DDS (scope)

**Track:** SITL. **Status:** scoping only (no code). **Owner:** SITL agent.
The rung below body-rate + thrust (P4): command PX4's **motor outputs directly**
(`ActuatorMotors`), bypassing the rate loop *and* control allocation, while still using
PX4 for arming / failsafe / HIL. On modern PX4 this is **ROS2/uXRCE-DDS only** — a new
transport alongside our MAVLink stack (`docs/OFFBOARD.md` ends at P4, the MAVLink ceiling).

Verified against the local checkout (**PX4 v1.17.0**), so the facts below are real, not
assumed.

---

## 0. Feasibility — YES, no PX4 rebuild

- `src/modules/uxrce_dds_client/dds_topics.yaml` already bridges the topics we need:
  `/fmu/in/offboard_control_mode`, `/fmu/in/actuator_motors`, `/fmu/in/vehicle_command`,
  `/fmu/out/vehicle_status`, `/fmu/out/timesync_status`. Nothing to add + recompile.
- SITL **autostarts the DDS client**: `rcS:324 uxrce_dds_client start -t udp -p <port>`
  (default UDP **8888**, `PX4_UXRCE_DDS_PORT`/`UXRCE_DDS_PRT`). We only add an **Agent** +
  a DDS client on our side.
- `ActuatorMotors.msg`: `float32[12] control`, normalized **[-1, 1]** (NaN = disarm),
  `MESSAGE_VERSION = 0`.
- `OffboardControlMode` has `direct_actuator` (read it in the tree). Set it true, all other
  flags false; stream at **>= 2 Hz** as the offboard "proof of life".

## 1. The load-bearing insight — a *thin* hybrid, not a second stack

**The apply path is unchanged.** In direct-actuator OFFBOARD, PX4 bypasses allocation and
publishes our motors to `actuator_outputs`; in SITL/HIL `simulator_mavlink` sends those as
`HIL_ACTUATOR_CONTROLS` — which our existing `Px4Backend` already applies. So our motor
command **round-trips through PX4's arming / failsafe / saturation gate** and comes back on
the *same MAVLink HIL loop we already have*:

```
our ActuatorMotors --(DDS)--> PX4 [arm/failsafe/saturate] --> actuator_outputs
    --> HIL_ACTUATOR_CONTROLS --(MAVLink, existing)--> Px4Backend --> Isaac
```

**DDS is needed for only two outbound topics:** `OffboardControlMode(direct_actuator=true)`
and `ActuatorMotors`. Everything else stays on the MAVLink we already own:
- **arm + switch to OFFBOARD** — reuse `Px4CommandLink` (`arm()`, `offboard_mode()`).
- **confirm OFFBOARD + telemetry** — reuse the heartbeat `custom_mode` + `LOCAL_POSITION_NED`
  parse.
- **apply** — reuse the whole HIL `Px4Backend` path.

So P5 = an **`ActuatorPilot`** (state -> `float32[12]` motors, the motor-level policy seam)
+ a **minimal DDS link** for those two topics + the existing offboard FSM for arm/mode. The
`vehicle_command` topic is also bridged, so arm/mode *could* move to DDS later, but keeping
them on MAVLink minimizes the new surface.

## 2. Transport choice — avoid full ROS2

We need a DDS (RTPS) participant to pub the two `/fmu/in/*` topics the Agent exposes. Three
options, lightest first:

| Option | What | Verdict |
|---|---|---|
| **Direct DDS (cyclonedds-python)** | pip DDS client + IDL for ~4 px4_msgs types; run the Micro XRCE-DDS **Agent** as a subprocess (like `Px4Process` launches PX4) | **Recommended** — no ROS2, fits our "pluggable transport" ethos |
| **Zenoh** | v1.17 ships a `zenoh` module (`src/modules/zenoh/dds_topics.yaml` exists); `zenoh-python` is pip-installable, **no C++ Agent** | Worth a look — possibly the lightest; newer/less-trodden |
| **Full ROS2 + px4_msgs + rclpy** | the Pegasus `ros2_backend` precedent | Heaviest; contradicts the torch-native kernel — avoid unless already in a ROS2 shop |

Either DDS option keeps the kernel torch-only; the DDS dep lives in an **opt-in group**
(like `sitl` for pymavlink) — a new `dds` group, never imported by the kernel.

## 3. Risks (ranked — the first is make-or-break)

1. **Lockstep x DDS timing (SPIKE THIS FIRST).** Our HIL loop is lockstep: PX4's clock is
   slaved to our `HIL_SENSOR` timestamps. The uXRCE-DDS client is **not lockstep-aware**
   (no `lockstep` reference anywhere in `uxrce_dds_client`), and it runs a **timesync** with
   the Agent (`/fmu/out/timesync_status`). Under sim-time != wall-time, does the
   `ActuatorMotors` we publish get delivered + processed deterministically before PX4
   computes each step's `actuator_outputs`? A 1-step lag is fine; nondeterministic
   drop/jitter is fatal. **This is the GO/NO-GO gate** — unverified, and the whole path
   rests on it.
2. **Version/hash coupling.** uXRCE-DDS type-hashes the messages; our IDL must match PX4
   **v1.17** exactly (`msg/versioned/` is versioned for this reason). Every PX4 bump can
   require regenerating the types. Brittle vs. our stable MAVLink codec.
3. **Dependency weight.** Even the "light" path adds the **Micro XRCE-DDS Agent** (a C++
   binary to build/install + launch) and a DDS python lib. Zenoh may drop the Agent.
4. **Two interleaved transports.** MAVLink HIL + DDS actuator, both ticked per lockstep
   step — a new coordination in the runner (vs. today's single-link loop).

## 4. Is it worth it? (honest position)

**Narrow benefit, large effort.** What P5 uniquely buys: PX4's arming / failsafe /
saturation / real ESC mapping applied to a *motor-level* policy, i.e. sim2real for hardware
that runs PX4's direct-actuator path. But:
- Our **RL backend already commands motors directly** (`Actuation.rotor_thrust`) with **zero
  PX4** — if you don't need PX4 in the loop, that already covers motor-level control.
- **P4 (body-rate + thrust) is the standard racing sim2real target** (Swift / champion
  drone-racing track body-rate + collective through a rate controller); motor-direct
  bypasses onboard stabilization and is harder to transfer.

**Recommendation:** do the **P5.0 spike** to settle risk #1, and only build the rest if
(a) the lockstep-DDS timing proves clean **and** (b) there's a concrete need for
PX4-in-the-loop *motor* control. Otherwise P4 + the direct RL backend already span the space.

## 5. Phased plan (spike-first)

- **P5.0 — the spike (GO/NO-GO, ~1 day, headless).** A standalone script: launch PX4 SITL
  (`none_iris`) + the Micro XRCE-DDS Agent (UDP 8888); over DDS publish
  `OffboardControlMode(direct_actuator=true)` + a **constant** `ActuatorMotors` (e.g. all
  0.5); arm + OFFBOARD via the existing `Px4CommandLink`; **verify via `HIL_ACTUATOR_CONTROLS`
  that our 0.5s come back once armed**, and that it's deterministic across repeated lockstep
  steps (no jitter/drops). This answers risk #1 before any abstraction is built.
- **P5.1 — DDS link.** `Px4DdsLink` mirroring the `Transport`/`Px4CommandLink` shape:
  publish `OffboardControlMode` + `ActuatorMotors`, subscribe `vehicle_status`. Opt-in `dds`
  dependency group. (Loopback testing is harder than MAVLink — likely a fake-Agent or an
  in-proc DDS participant for unit tests.)
- **P5.2 — ActuatorPilot + commander.** `ActuatorPilot` (state -> `float32[12]`, the motor
  policy seam; a stand-in that mirrors P4's stabilizer -> per-rotor thrust for validation) +
  a `DirectActuatorCommander` that streams the two DDS topics and **reuses the P4 offboard
  FSM** (pre-stream -> OFFBOARD -> arm) over the MAVLink command link.
- **P5.3 — runner + live.** Tick the DDS commander alongside the HIL step; live-validate a
  motor-level maneuver (e.g. a differential-motor yaw), checking the applied
  `HIL_ACTUATOR_CONTROLS` matches our commanded motors under arming.
- **P5.4 — the policy seam.** Wire an RL/geometric motor policy into `ActuatorPilot`
  (coordinate with the RL track, as with P4).

## Resolution — the passive harness (built + validated)

The scope above assumed isaacflight might speak DDS. The **Pegasus `dev_branch_logical`
reference** (commit `97d1807`, a working direct-actuator setup) settles it the other way,
and cheaper: **isaacflight speaks no ROS/DDS at all.** The controller is an EXTERNAL ROS2
node; PX4 is the hub (`PX4 <-HIL/MAVLink-> Isaac` + `PX4 <-uXRCE-DDS-> ROS node`); PX4's
computed actuators come back to Isaac on the unchanged HIL link. isaacflight's whole job is
a **passive, real-time HIL harness**.

What that reference taught us (its hard-won fixes, adopted here):
- **Lockstep must be off.** HIL lockstep deadlocks the instant DDS offboard traffic makes
  PX4 skip a control cycle. -> our `LockstepSession.poll` (non-blocking) + `Px4Backend(
  realtime=True)` + a wall-clock-paced loop.
- **`UXRCE_DDS_SYNCT=0` is the key PX4 param.** PX4 SITL runs sim-time; a ROS2 node stamps
  wall-clock; with re-stamping on, the offboard setpoint reads stale and PX4 refuses
  OFFBOARD. Plus `COM_DISARM_LAND/PRFLT=0` for ground testing. -> `sitl_launch` auto-sets
  them via `Px4CommandLink.set_param` (persist once with `param save`).
- **Mode-first-then-arm**, DDS QoS = BEST_EFFORT/TRANSIENT_LOCAL/KEEP_LAST-1, and
  `direct_actuator` is **open-loop** (equal thrust tumbles; a real controller computes
  per-motor values). These live in the *external node*, not isaacflight.

**Built:** `LockstepSession.poll`, `Px4Backend(realtime=)`, `build_iris_rig(realtime=)`,
`Px4CommandLink.set_param`, `mavlink/xrce_agent.py` (`XrceAgent` launcher), and the
`isaacflight-sitl-launch` console command (`apps/sitl_launch.py`). Loopback tests cover
`poll` (non-blocking, never deadlocks) and
`set_param`. **Validated live (headless):** the harness boots Isaac + PX4 + MicroXRCEAgent,
sets the params, and runs the real-time non-blocking HIL loop stably (no deadlock/timeout,
`rtf ~0.85`), idling disarmed until an external controller flies it.

### Run it (direct actuator, end to end) — automated with apl20

`scripts/direct_actuator_test.sh` runs the whole loop unattended and asserts a PASS. It flies
the harness with **apl20** (`~/lidar_ws/src/apl20`, "Autopilot Lite for C++20") — a *real
closed-loop* cascade (attitude -> rate -> per-motor allocation) that subscribes PX4 odometry
and publishes `ActuatorMotors(direct_actuator)`, i.e. exactly the motor-level controller P5
targets, not a constant-thrust probe.

```sh
scripts/direct_actuator_test.sh [STEPS] [ALT_m]   # defaults 20000 2.0
```
It (1) boots the harness `--agent` (PX4 + Isaac + MicroXRCEAgent), waits for
`PASSIVE harness running`; (2) `ros2 run apl20_ros autopilot_node --ros-args --params-file
scripts/apl20_iris.yaml` (the iris gain tune); (3) streams a hover setpoint (`PoseStamped`,
ENU z-up) at 50 Hz — apl20 arms after ~200 setpoints; (4) watches the harness log and PASSes
only when the craft **settles** within 0.75 m of the setpoint (a mere climb-past no longer
passes). Teardown is all SIGKILL, by process-group + by name — the harness does not self-clean
on a signal, so we reap every escapee (the `uv`-reparented python that hosts Isaac in-process,
the orphaned PX4 on 4560) directly.

**The iris gain tune (`scripts/apl20_iris.yaml`).** apl20's defaults target the `gz_x500`; the
one genuine mismatch is `hover_thrust` — the iris (TWR 2) hovers at ~0.5 collective, not the
x500's 0.70. At 0.70 "hover" was 40% too hot, so the velocity integral had to unwind a large
bias and the craft blew past a 2 m setpoint to **9 m**. x500 vs iris arm geometry + KM are
~identical (0.13 x 0.20-0.22, KM 0.05), so the hard-coded allocator and the inner loops carry
over unchanged. Gotcha: the launch file passes `hover_thrust` as a `LaunchConfiguration`
*string*, which silently fails to override the double param — hence `ros2 run --params-file`
(typed doubles) rather than the launch.

**Validated live (headless).** apl20 captured its start pose, went `AIRBORNE -> tracking
setpoints`, PX4 armed, and the harness logged **differential** per-motor commands — e.g.
`armed=True controls[:4]=[0.51,0.57,0.52,0.56]`. With the iris tune it now **hovers near the
setpoint** (max ~2.2-3.3 m, settles ~1.6-2.6 m at a 2.0 m target across runs — down from the
9 m blow-up), teardown clean (GPU back to baseline, no leaked PX4/Isaac). That closes the
loop: apl20's `ActuatorMotors` round-trip through PX4's arm/saturation gate, back over HIL,
into Isaac, and fly the drone.

Manual equivalent, if you want the pieces by hand:
```sh
# one-time in the pxh> console (persists); the harness also sets these each boot
param set UXRCE_DDS_SYNCT 0; param set COM_DISARM_LAND 0; param set COM_DISARM_PRFLT 0; param save

env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
    isaacflight-sitl-launch --headless --agent   # then fly it from ROS2
```
The `--rate` (P4) and offboard-position (P3) paths remain the MAVLink-native, in-process
seams; this harness is the DDS/ROS sim2real seam. Swapping apl20's cascade for a trained
motor policy flies the same node — and then real PX4 hardware — unchanged.

## Sources

- PX4 ROS2/DDS offboard (direct_actuator, ActuatorMotors) — https://docs.px4.io/main/en/ros2/offboard_control
- OffboardControlMode message — https://docs.px4.io/main/en/msg_docs/OffboardControlMode
- uXRCE-DDS (PX4-ROS2/DDS bridge) — https://docs.px4.io/main/en/middleware/uxrce_dds.html
- PX4 SITL lockstep simulation — https://docs.px4.io/main/en/simulation/
- Local: `src/modules/uxrce_dds_client/dds_topics.yaml`, `msg/versioned/ActuatorMotors.msg`,
  `ROMFS/px4fmu_common/init.d-posix/rcS` (v1.17.0).
