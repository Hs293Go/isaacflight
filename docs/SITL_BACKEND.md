# SITL backend track — plan

The PX4 software-in-the-loop path: a `Backend` that flies a kernel `Vehicle` from a real
PX4 autopilot over MAVLink HIL. PX4 only (no ArduPilot). Lives in `isaacflight.mavlink`
(opt-in `sitl` group, pymavlink; never imported by the kernel). Companion to `docs/HANDOFF.md`.

## Why (Pegasus design review, condensed)

Pegasus's `PX4MavlinkBackend` is one ~850-line `carb`-coupled god-class that welds the wire
codec, the lockstep state machine, and the PX4 process launch together. It:

- **blocks the physics thread forever** on a no-timeout `recv_match(blocking=True)` — a slow
  or dead PX4 deadlocks the whole sim (the hang `CLAUDE.md` flags);
- is **untestable without a live PX4** (codec + FSM are inseparable);
- uses **scalar / stringly-typed** sensor structs (`data["linear_acceleration"][0]`,
  `if sensor_type=="IMU"`), hand-rolled inline frame conversions, and bare `except:`;
- reimplements per-rotor scaling (`input_offset`/`input_scaling`/`zero_position_armed`).

quadsim (fsc) cleaned the packaging (explicit `px4_dir`, env-race fix, lazy ROS2, a `stop()`
bug) but kept the structural flaws.

## Our design — three separable, independently-testable layers

| Layer | Module | Tested |
|---|---|---|
| Wire codec (HIL encode/decode, geodetic home) | `mavlink/hil.py` | ✅ loopback, no PX4/Isaac |
| Pluggable transport (Protocol + loopback + pymavlink) | `mavlink/transport.py` | ✅ loopback |
| Timeout-aware lockstep FSM | `mavlink/lockstep.py` | ✅ loopback (incl. the timeout) |
| PX4 process launch | `mavlink/px4_process.py` | ✅ |
| `Px4Backend(Backend)` | `mavlink/px4_backend.py` | ✅ loopback |
| Concrete `LockstepRunner` | `mavlink/runner.py` (NOT `lab/runner.py`) | ✅ fakes |
| Live PX4 wire smoke | `examples/sitl_smoke.py` | ✅ round-trip |
| Isaac-vehicle integration | `examples/sitl_hover.py` | ✅ loop runs live |

Improvements over Pegasus: the hang is **structurally quarantined in `LockstepRunner`** AND
the FSM `exchange` carries a **deadline** (`LockstepTimeoutError`, not a hang); typed
measurements (`ImuMeasurement`/`LocalPositionMeasurement`) feed HIL directly; `State`'s
NED-FRD accessors do the frame work; no `carb`, no bare `except:`; a **loopback transport**
makes the codec + FSM testable with neither Isaac nor PX4 booted.

## Integration with the new `Motor` / `Quadrotor` abstraction  ← updated

The airframe was refactored to own a pluggable motor model, and this **simplifies the
backend** (drops Pegasus's per-rotor scaling entirely):

- `motor.py`: `Motor.step(action[-1,1], dt) → (thrust[N], reaction|None)` —
  `InstantMotor` (linear curve) or `LaggedMotor` (first-order spin-up lag + the OQCRL
  `i_rotor·dW` yaw reaction). Command convention: **action ∈ [-1,1]**, `0.5·(action+1)` =
  throttle ∈ [0,1]; `action=0` ≈ hover at TWR≈4.
- `Quadrotor.thrusts(action[-1,1], dt) → (thrust, yaw)` force-at-links — runs the motor,
  allocates thrust to the wrench, folds the reaction into yaw. The env applies
  `Actuation(wrench=(force, torque))`.

**Consequence for `Px4Backend`:** it does NOT reimplement a thrust curve (no
`input_offset`/`input_scaling`/`zero_position`). It only:
1. reads PX4's `HIL_ACTUATOR_CONTROLS` (normalized per-motor outputs),
2. **remaps PX4 `[0,1]` throttle → our `[-1,1]` action**: `action = 2·throttle − 1`,
3. reorders PX4 motor index → our rotor-geometry index (a small permutation; PX4's airframe
   layout vs the SourceOne/betaflight geometry in `Quadrotor`),
4. emits the normalized action; the airframe's **shared `Motor`/`Quadrotor.thrusts`** turns it
   into the wrench — the SITL and RL paths converge on ONE thrust model.

So `Px4Backend.actuation()` returns the same normalized-action contract the RL policy emits;
the `LockstepRunner` applies it through `Quadrotor.thrusts` exactly like `_apply_action`. The
`LaggedMotor`'s internal spin-up state is just part of the plant PX4 closes its loop around;
the runner steps the motor once per HIL exchange.

**To verify in the live smoke (not assumed):**
- PX4 multirotor `HIL_ACTUATOR_CONTROLS` output range (assumed `[0,1]`; confirm vs the actual
  `~/src/PX4-Autopilot` SITL output) and the **motor-index ↔ rotor-geometry permutation**.
- That `action=0` (PX4 throttle 0.5) sits near the airframe's true hover throttle, else PX4's
  mixer and our curve disagree on the operating point.

## Remaining steps

3. **`Px4Process`** — launch/kill the PX4 SITL subprocess (env-*copy*, no global mutation —
   quadsim's fix); binary at `~/src/PX4-Autopilot/build/px4_sitl_default/bin/px4`. No motor
   coupling; safe to build now.
4. **`Px4Backend(Backend)`** — `update_state(State)` + `update_sensor(Imu/LocalPosition
   measurements)` → `LockstepSession.exchange` (State NED-FRD accessors + `GeodeticHome` for
   HIL); `actuation()` → the `[0,1]→[-1,1]` remap above → `Actuation`. Loopback-testable.
5. **Concrete `LockstepRunner`** (timeout-aware) tying Vehicle + Sensor + `Px4Backend`; new
   file to stay clear of the parallel `lab/runner.py` work.
6. **Live SITL smoke** vs `~/src/PX4-Autopilot` — background + poll (PX4 lockstep can hang);
   verify the two points above, then a PX4 takeoff/hover holds on the simulated vehicle.

## Status
Steps 1–5 done + unit-tested with NEITHER Isaac NOR PX4 booted (16 mavlink tests): codec,
transport, timeout-aware lockstep FSM, process launcher, `Px4Backend`, and the concrete
`Px4LockstepRunner` (over a fake vehicle + loopback). Step 6 (live) **partially validated**:
`examples/sitl_smoke.py` reaches `[OK] lockstep round-trip established` against real PX4
(model `none_iris`) — heartbeat + the HIL_ACTUATOR_CONTROLS stream flow. Two bugs the live
run forced out, both fixed + tested: PX4 rejects a zero HIL timestamp (use non-zero
monotonic); and the lockstep **warmup deadlock** — PX4 needs several sensor samples before
its first actuator, so `exchange` polls non-blocking (returns None) until the first actuator,
then enters strict block-with-deadline lockstep (the runner quarantines the block).

## Isaac-vehicle integration (`examples/sitl_hover.py`)
PX4 flies the real Isaac PhysX drone over HIL. The loop runs end-to-end **live**: PX4's
`HIL_ACTUATOR_CONTROLS` -> `Quadrotor.thrusts` force-at-links -> PhysX -> genuine `Imu`/`LocalPosition`
-> HIL, gated by the lockstep; a command link (`udpin:14540`) arms + commands AUTO.TAKEOFF
and PX4 ACKs. Real bugs the live run forced out, all fixed + committed:
- **`SensorBits.BARO` was wrong** (`0b1101_0000_0000` = 3328, not 6656 — a dropped bit in the
  nibble grouping). PX4 gates on `(fields & BARO) == BARO`, so it saw NO baro -> "barometer
  missing" -> arm denied. The test now asserts the exact mask.
- **device**: `Px4Backend` emits the action on the airframe/vehicle device (was CPU -> cuda).
- **ground-contact**: a motors-off free-flyer free-falls (no collision) and diverges PX4's
  height estimate; pin it to spawn while disarmed, release on arming.
- **sensor noise**: PX4 rejects perfectly-constant (held) sensors as STALE; dither the baro
  + drive the IMU/GPS noise configs.

Preflight progressed **missing-baro -> received-baro**; the last open step is **BARO STALE ->
arm -> climb**. Blocked here only by live-iteration friction, not code: Isaac hangs on
`sim_app.close()` and the orphaned `kit` holds the GPU, crashing the next boot (kill GPU
compute-app PIDs between runs). Pending empirical: motor-index permutation, hover throttle.

Harness nit: port 4560 lands in TIME_WAIT between runs — the smoke/hover retry the bind.
