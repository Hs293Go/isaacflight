# PX4 SITL offboard control — research, critique, and plan

**Track:** SITL. **Status:** design proposal (no code yet). **Owner:** SITL agent.
Scope is the `isaacflight.mavlink` module + a new example; the kernel and the RL/lab
layers are untouched. This builds directly on the shipped HIL stack (`5b5abf6`, `26cfcec`).

---

## 0. What "offboard" means here (and what we already have)

Two distinct PX4-SITL modes of driving the vehicle:

- **HIL plant loop (shipped).** PX4 runs the *whole* autopilot — EKF, position/attitude/rate
  controllers, mixer. We feed it simulated sensors (`HIL_SENSOR`/`HIL_GPS`) and apply the
  `HIL_ACTUATOR_CONTROLS` it returns. PX4 is the brain; we are the plant. This is
  `Px4Backend` + `LockstepSession` + `HilCodec`, driven by `Px4LockstepRunner`.
- **Offboard command loop (this doc).** An *outer* loop where **our** code streams
  setpoints (position / velocity / attitude / body-rate + thrust) over MAVLink and PX4's
  controllers track them. PX4 still flies; we supply the reference. This is the standard
  PX4 `OFFBOARD` flight mode.

Today `sitl_hover.py` gets airborne with **`AUTO.TAKEOFF`** (a *mission*-style autonomous
climb to a fixed altitude) — `arm` + `MAV_CMD_DO_SET_MODE(main=AUTO, sub=TAKEOFF)` +
`NAV_TAKEOFF`, sent over a **second** MAVLink link (`udpin:localhost:14540`,
`sitl_hover.py:211`). That is *not* offboard — PX4 chooses the trajectory. Offboard is
the missing piece: programmatic, per-step setpoint control from our side.

**What already exists that offboard reuses:**
- `px4_commands.py` — tested COMMAND_LONG builders (`arm`, `auto_takeoff_mode`,
  `nav_takeoff`). We add `offboard_mode()` here.
- The `Transport` abstraction + `loopback_pair` (`transport.py`) — lets the whole path
  unit-test with no socket/PX4.
- `conversions.py` — `vec_enu_ned`, `vec_flu_frd`, `quat_aero_isaac` (the exact ENU-FLU ↔
  NED-FRD converters the HIL path already uses; setpoints reuse them, so one convention).
- The 14540 GCS link + arm/mode/ack/`LOCAL_POSITION_NED` parsing — but it lives **inlined
  in the example** (`sitl_hover.py:211-329`), untested. Phase 0 extracts it.

---

## 1. How Pegasus does it — it doesn't

Exhaustive search of the `quadsim` fork (agent-verified, zero matches for
`SET_POSITION_TARGET_LOCAL_NED`, `SET_ATTITUDE_TARGET`, `COMMAND_LONG`, `MAV_CMD_DO_SET_MODE`,
`MAV_CMD_COMPONENT_ARM_DISARM`, `type_mask`, `custom_mode`, `offboard`, or the px4_msgs
`OffboardControlMode`/`TrajectorySetpoint`):

- `PX4MavlinkBackend` is a **pure HIL SITL backend** — the only MAVLink surface is
  `hil_sensor_send` / `hil_gps_send` out and `HIL_ACTUATOR_CONTROLS` in. It never arms,
  never sets a mode, never sends a setpoint. It only *reads the arm bit* out of the inbound
  actuator message to gate the props.
- **Arming, mode, and flight are delegated to an external GCS** — QGroundControl, MAVSDK,
  or the `pxh>` console — over PX4's own ports, entirely outside Pegasus.
- The **ROS2 backend is not offboard either**: it subscribes to per-rotor
  `Float64 .../rotor{i}/ref` and drives rotors *directly, bypassing PX4* — an actuator-level
  bridge, the opposite of a px4_msgs uXRCE-DDS offboard interface.
- Single MAVLink link per vehicle (`tcpin:4560+id`), all on the physics thread; the one
  wall-clock coupling is a 1 Hz heartbeat paced by `time.time()`.

**Takeaway:** there is no Pegasus offboard design to port. The realistic reference points
are the two *external* ways PX4 offboard is normally done, and we can beat both for our use:

| Approach | What it is | Why it doesn't fit us |
|---|---|---|
| **MAVSDK offboard plugin** | External process, rich mission/offboard API | Separate process, wall-clock paced → non-deterministic, unreproducible, not in the lockstep; can't unit-test in our loop |
| **ROS2 uXRCE-DDS** (`OffboardControlMode`+`TrajectorySetpoint`) | px4_msgs over DDS | Needs the ROS2/DDS stack + agent; free-running node races the sim clock; heavy dep for a torch-native kernel |
| **In-loop MAVLink (this plan)** | Setpoints streamed inside our sim step | Deterministic, lockstep-native, loopback-testable, zero extra process |

---

## 2. PX4 offboard requirements (the rules we must satisfy)

From the PX4/MAVLink docs (sources at bottom):

1. **Pre-stream before the switch.** PX4 refuses to arm-in-offboard or switch-to-offboard
   unless a setpoint stream is *already* arriving at **≥ 2 Hz for ≥ 1 s**. ("Proof of life.")
2. **Keep streaming.** If the rate drops below 2 Hz mid-flight, PX4 fails safe after
   `COM_OF_LOSS_T` (switches out of OFFBOARD, lands/RTL per `COM_OBL_RC_ACT`).
3. **Frames.** Only `MAV_FRAME_LOCAL_NED` and `MAV_FRAME_BODY_NED` are honored for
   `SET_POSITION_TARGET_LOCAL_NED`.
4. **`type_mask` is an *ignore* mask** — a set bit means "ignore this field." Getting it
   wrong is the single most common offboard bug. `SET_POSITION_TARGET_LOCAL_NED`: bits 0-2
   pos, 3-5 vel, 6-8 accel, 9 force, 10 yaw, 11 yaw_rate. `SET_ATTITUDE_TARGET`: bit0-2 body
   roll/pitch/yaw rate, bit6 thrust, bit7 attitude.
5. **OFFBOARD custom mode** = `MAV_CMD_DO_SET_MODE` with base `CUSTOM_MODE_ENABLED`,
   `custom_main_mode = 6` (OFFBOARD), sub = 0. Confirm active by reading `HEARTBEAT.custom_mode`
   (main = `(custom_mode >> 16) & 0xFF == 6`).

**The lockstep advantage (why in-loop beats a timer thread).** PX4 measures the
`COM_OF_LOSS_T` timeout against its `hrt` clock, which under HIL lockstep is *slaved to our
`HIL_SENSOR` timestamps*. If we emit exactly one setpoint per sim step, the stream is ≥ 2 Hz
*in sim-time* no matter how slow the wall clock runs (shader warmup, windowed rendering, a
paused sim). A MAVSDK/ROS2 wall-clock stream has no such guarantee — it can starve the
offboard link precisely when the sim hitches. *(Verify live: confirm the offboard timeout is
sim-time under lockstep, as the HIL actuator path already is.)*

---

## 3. How we do better

1. **In-loop & lockstep-native.** Setpoints are produced and sent inside `runner.step()`;
   cadence = sim step; reproducible bit-for-bit. No second process, no wall-clock race.
2. **Typed setpoints, derived masks.** `PositionTarget`/`AttitudeTarget` dataclasses with
   `Optional` fields; the encoder *computes* the ignore-mask from which fields are set. The
   footgun is designed out and unit-tested against the spec.
3. **One frame convention.** Setpoints convert ENU-FLU → NED-FRD through the *same*
   `conversions` helpers the HIL sensors use (verified to machine-ε). Author in kernel-native
   ENU-FLU; NED only touches the wire.
4. **Loopback-testable end to end.** The mask math, frame conversion, and the whole
   arm→mode→track state machine are locked down headless with a fake PX4 — no Isaac, no PX4
   process. Pegasus's god-class + external GCS cannot be tested this way.
5. **Pilot = inverse of Backend.** `Backend` reads PX4's actuator (PX4→us). A **`Pilot`**
   produces a setpoint (us→PX4). Symmetric abstraction; the *same* pilot object that flies
   offboard-SITL is the seam for flying real hardware later (sim2real).
6. **Extraction cleanup.** The ad-hoc GCS plumbing inlined in `sitl_hover.py` becomes a
   tested `Px4CommandLink` module component.
7. **Blocking stays quarantined.** Any retry/timeout lives in the `LockstepRunner`, never
   reaching the vectorized trainer (the two-runner split holds).

**Honest caveat.** MAVSDK gives takeoff/land/goto/mission *for free*. We deliberately
implement only the thin offboard slice (stream + arm + mode). If we ever need rich mission
logic, MAVSDK-as-an-external-GCS remains the pragmatic escape hatch — but not for the
deterministic, in-loop control that is the point here.

---

## 4. Design — components (all in `isaacflight.mavlink`)

```
Pilot (ABC)                 state,t -> PositionTarget | AttitudeTarget   (inverse of Backend)
  HoverPilot / WaypointPilot / RatePilot

setpoints.py                PositionTarget / AttitudeTarget dataclasses
  .encode(codec, t_usec) -> bytes     # derived type_mask + ENU->NED / FLU->FRD at the wire

px4_commands.py  (+)        offboard_mode()   # MAV_CMD_DO_SET_MODE main=6 sub=0

command_link.py             Px4CommandLink(transport, codec)             # extracted from example
  present_gcs() / send_command(cmd,params) / send_setpoint(bytes)
  pump() -> LinkStatus(armed, custom_mode, ekf_pos_ned, statustexts, acks)

offboard.py                 OffboardSession(command_link)                # the FSM
  states: WAIT_HB -> PRE_STREAM(>=1s @ step rate) -> SET_OFFBOARD ->
          confirm HEARTBEAT.custom_mode -> ARM(retry until ACCEPTED) -> TRACK [-> LAND]
  Px4Commander = command_link + session + pilot     # one object the runner ticks

runners.py / mavlink/runner.py
  Px4LockstepRunner(..., commander: Px4Commander | None = None)
    step(): <HIL exchange + apply as today>; if commander: commander.update(state, t)
```

**Links:** two, both already in play — HIL on `tcpin:4560` (`Transport`), command/offboard on
`udpin:14540` (wrap in the same `Transport` so it's loopback-testable). The HIL inner loop
feeds the plant; the offboard outer loop feeds the setpoint; PX4 runs everything between.
Both paced by the single lockstep step.

---

## 5. Plan — phased, test-first

**Phase 0 — extract the command link (no behavior change).**
Pull the 14540 GCS/command/ack code out of `sitl_hover.py` into `command_link.py`
(`Px4CommandLink` over a `Transport`): GCS heartbeat, `send_command`, and a `pump()` that
parses HEARTBEAT(armed, custom_mode) / COMMAND_ACK / LOCAL_POSITION_NED / STATUSTEXT into a
`LinkStatus`. Rewire `sitl_hover.py` to use it (still AUTO.TAKEOFF → identical flight).
*Test:* loopback command_link unit test (send arm → fake PX4 ACKs → status flips armed).

**Phase 1 — setpoint messages (headless).**
`setpoints.py`: `PositionTarget(position?, velocity?, yaw?, yaw_rate?)` and
`AttitudeTarget(attitude?, body_rate?, thrust?)`, each `.encode()` deriving the `type_mask`
and converting ENU-FLU→NED-FRD via `conversions`. Add `offboard_mode()` to `px4_commands.py`.
*Test:* mask values vs the spec table; a position-only target ignores vel/accel/yaw_rate;
frame conversion of a known ENU vector/quat matches `conversions`.

**Phase 2 — offboard FSM + pilots (headless).**
`offboard.py`: `OffboardSession` FSM (pre-stream count → set OFFBOARD → confirm via heartbeat
→ arm with the EKF-settle retry we already use → track) + `Pilot` ABC + `HoverPilot`.
`Px4Commander` composes link+session+pilot.
*Test:* loopback FSM — a fake PX4 that heartbeats, ACKs DO_SET_MODE, reports `custom_mode`
OFFBOARD, ACKs ARM; assert the session reaches TRACK only after ≥1 s of pre-stream and never
requests OFFBOARD before streaming.

**Phase 3 — runner + live example.**
Add `commander` to `Px4LockstepRunner`; new `examples/sitl_offboard.py`: hover-hold at 1.5 m,
then a lateral step, then a small trajectory — dogfooding the whole stack. Validate live vs
real PX4 headless (background boot + poll the result file — the established pattern).
*Success metric:* enters OFFBOARD + arms; PX4 `LOCAL_POSITION_NED` (EKF) tracks the commanded
setpoint **and** the true Isaac state to a tight tolerance (reuse the truth-vs-EKF diagnostic
from the hover work).

**Phase 4 — racing modality (the sim2real bridge).**
`AttitudeTarget` body-rate + thrust path + a `RatePilot`. This is the setpoint an RL policy or
a geometric controller emits — the seam where the racer's policy flies the *real PX4 rate
loop* in SITL, then hardware. (Coordinate with the RL track before wiring a policy in.)

**Files touched (all SITL-owned):** `mavlink/command_link.py` (new), `mavlink/setpoints.py`
(new), `mavlink/offboard.py` (new), `mavlink/px4_commands.py` (+`offboard_mode`),
`mavlink/runner.py` (+`commander`), `examples/sitl_hover.py` (rewire), `examples/sitl_offboard.py`
(new), tests under `tests/`. No kernel, lab, or RL files.

---

## Progress

- **P0 — command-link extraction ✅ (live-validated).** `mavlink/command_link.py`
  (`Px4CommandLink` + `LinkStatus`) over a `Transport`; `sitl_hover` rewired to it (dropped
  the inline `mavutil`/`send_cmd`/recv-loop/GCS-heartbeat). `tests/test_command_link.py`
  (loopback). **Live:** a real PX4 boot armed + took off to 2.45 m through the extracted
  link (DO_SET_MODE/ARM/NAV_TAKEOFF all ACCEPTED; EKF tracked truth to ~4 cm) — behavior-
  preserving.
- **P1 — typed setpoints ✅ (headless).** `mavlink/setpoints.py` (`PositionTarget` /
  `AttitudeTarget`, derived `type_mask`, ENU-FLU→NED-FRD via `conversions`);
  `px4_commands.offboard_mode()`; `Px4CommandLink.send_setpoint()`.
  `tests/test_setpoints.py` (mask/frame/quat + a yaw-formula guard vs `quat_aero_isaac`).
  All ruff-clean; SITL + kernel suites green.
- **P2 — offboard FSM + pilots ✅ (headless).** `mavlink/offboard.py`: `Pilot` ABC (the
  inverse of `Backend`) + `HoverPilot`; `OffboardSession` (pre-stream → DO_SET_MODE(OFFBOARD)
  → confirm via heartbeat `custom_mode` → arm-with-retry → track); `Px4Commander` (link +
  pilot + session, ticked once per sim step). `tests/test_offboard.py` (loopback FSM vs a
  fake PX4: proves `track` is reached only after the pre-stream + OFFBOARD + arm confirms,
  and that arm resends until it takes). Ruff-clean; 89-test suite green.
- **P3 — runner + example ✅ (LIVE-VALIDATED).** `Px4LockstepRunner` gained an optional
  `commander`, ticked once per step (after the HIL apply) with the read state + sim time
  (`test_px4_runner.py` covers the tick). The example is an **`--offboard` flag on
  `sitl_hover.py`** rather than a separate file: it shares 100% of the (intricate,
  live-validated) iris rig with zero duplication, and leaves the AUTO.TAKEOFF path
  byte-identical when off. `Px4CommandLink.local_ned` + `Px4Commander.last_status` let the
  loop READ PX4 without double-pumping the commander-owned link.
  **Live (real PX4, headless):** `pre_stream → request_offboard(k=1000) → arm → track(k=1500)`,
  climbed to a stable **1.56 m** hover on the 1.5 m setpoint (vz≈0), EKF tracked truth to
  ~4 cm, every DO_SET_MODE(OFFBOARD)/ARM ACCEPTED →
  `[OK] PX4-flown offboard hover (state=track)`.
- **P3.1 — waypoint routes + a square ✅ (LIVE-VALIDATED).** `WaypointPilot` (a `Pilot`
  that streams a corner list, advancing once settled within `tolerance` for
  `min_dwell_steps`), a `--square s` mode on the example (climb to centre, the 4 corners,
  close, return), and an early-exit on route completion. `test_offboard.py` covers advance /
  dwell-reset / done-at-last. **Live:** flew a 1.5 m square — all four corners in order
  (±0.75, ±0.75) then back to centre, EKF tracking truth ~0.1 m →
  `[OK] PX4-flown offboard square (wp=6/6 done=True)`. *Tuning note:* PX4's position
  controller approaches each setpoint asymptotically, so a tight 0.2 m tolerance stalled
  advancement; 0.3 m (skip the slow tail) + a 40-step dwell traces the route cleanly.
- **P4 — racing modality (body-rate + thrust) ✅ LIVE-VALIDATED.**
  `RatePilot` emits `AttitudeTarget(body_rate, thrust)` — PX4's rate loop is the only PX4
  controller in the loop, so the outer loop (here a stand-in level + altitude-hold + a
  commanded yaw-rate; a policy later) lives in the pilot. `--rate`/`--yaw_rate`/
  `--hover_thrust` on the example; the verdict checks PX4's measured yaw-rate tracks the
  command. `test_offboard.py` covers the control law (emits rate+thrust not attitude; tilt
  -> leveling body-rate; level+at-target -> only the yaw-rate at hover collective).
  **Live (real PX4, headless):** entered OFFBOARD + armed on the rate+thrust stream, took
  off + held **1.5 m** (altitude PD on collective), stayed **level** (roll/pitch ~0° --
  leveling sign confirmed correct), and spun yaw at the commanded 0.5 rad/s with PX4's
  rate loop tracking true `wz` to ~0.02 rad/s → `[OK] offboard rate (cmd +0.50 meas +0.50)`.
  Coordinate with the RL track before wiring a real policy into the `RatePilot` seam.
  *(Op note: the live boot needs a clear GPU -- a concurrent Isaac session fails CUDA init;
  wait for it to exit rather than running two.)*
- **Refactor -- example split ✅.** The `sitl_hover --offboard/--square/--rate` flag-soup was
  split by control paradigm over a shared rig (`examples/_sitl.py`: `build_iris_rig`, prop
  spin, drag, `SitlLog`, `resolve_steps`): `sitl_hover` = AUTO.TAKEOFF, `sitl_waypoint_nav` =
  offboard position (hover / `--square`), `sitl_rate_control` = offboard body-rate. `--steps`
  is now `0`=auto-size-to-mission, warning if an explicit value is too short (the demo used
  to just cut off at the step budget). Each example is a focused, self-contained loop.

## Sources

- PX4 Offboard Mode — https://docs.px4.io/main/en/flight_modes/offboard
- MAVLink Offboard Control Interface — https://mavlink.io/en/services/offboard_control.html
- MAVLink common messages (SET_POSITION_TARGET_LOCAL_NED / SET_ATTITUDE_TARGET type_mask) —
  https://mavlink.io/en/messages/common.html
- PX4 Offboard Control (ROS2 uXRCE-DDS reference) — https://docs.px4.io/main/en/ros/offboard_control
