# Integration with SITL

SITL — *software in the loop* — flies the Isaac PhysX vehicle from a **real PX4 autopilot** over
MAVLink HIL. PX4 runs its true firmware (EKF2, position/attitude controllers, the mixer); Isaac
is the plant it closes its loop around. This is how you validate that a craft is flyable by the
actual autopilot, not just by a hand-tuned or learned controller.

```mermaid
sequenceDiagram
    participant PX4 as PX4 (real firmware)
    participant Isaac as Isaac (PhysX plant)
    loop one HIL exchange per physics tick
        Isaac->>PX4: HIL_SENSOR / HIL_GPS (IMU, baro, mag, GPS — NED-FRD)
        PX4->>Isaac: HIL_ACTUATOR_CONTROLS (per-motor throttle [0,1])
        Note over Isaac: throttle → action → Quadrotor.thrusts → force-at-links → step PhysX
    end
```

!!! abstract "The two-runner split — where the hang lives"
    SITL is **blocking, single-vehicle, wall-clock** — the opposite of the batched RL env. That
    blocking MAVLink round-trip (and its deadlock risk) is **quarantined in the
    `Px4LockstepRunner`** and nowhere else. The vectorized RL path
    ([RL Policies](rl_policies.md)) never blocks on an external process, so a stuck PX4 can never
    reach the trainer. Same `Vehicle` / `State` / `Sensor` / `Actuation` contract, different
    execution model.

## The architecture — separable, independently testable layers

Pegasus welds the wire codec, the lockstep state machine, and the PX4 process launch into one
~850-line class that can't be tested without a live autopilot. isaacflight splits them, so each
layer unit-tests on an **in-memory loopback** with no socket, no PX4, and no Isaac:

| Layer | Module | What it does |
|---|---|---|
| Wire codec | `mavlink/hil.py` (`HilCodec`) | encode `HIL_SENSOR`/`HIL_GPS`, decode `HIL_ACTUATOR_CONTROLS` |
| Transport | `mavlink/transport.py` | pluggable byte channel — loopback for tests, pymavlink UDP/TCP for real PX4 |
| Lockstep FSM | `mavlink/lockstep.py` (`LockstepSession`) | one `exchange` per step; block **with a deadline** for the actuator reply |
| Process launch | `mavlink/px4_process.py` (`Px4Process`) | launch/kill the prebuilt PX4 SITL binary in its own env copy |
| Backend | `mavlink/px4_backend.py` (`Px4Backend`) | the kernel `Backend`: state + sensors → exchange → normalized action |
| Runner | `mavlink/runner.py` (`Px4LockstepRunner`) | the single-vehicle SITL loop; the blocking call lives here |
| Command link | `mavlink/command_link.py` (`Px4CommandLink`) | the GCS-side arm / mode / takeoff + telemetry link |

This whole module is the opt-in `sitl` dependency group (pymavlink); **the kernel never imports
it**, so the kernel still imports without pymavlink installed.

### Two independent MAVLink links

- **HIL** (`tcpin:localhost:4560`) — PX4 dials in; sensors out, actuators back. This is the
  lockstep plant loop.
- **GCS command** (`udpin:localhost:14540`) — you present as a ground station (system 255) and
  send `COMMAND_LONG` (arm, set mode, takeoff), parsing telemetry (`HEARTBEAT`, `COMMAND_ACK`,
  `LOCAL_POSITION_NED`, `STATUSTEXT`) back. PX4 gates arming on a *live* control source, so the
  command link must emit a ~1 Hz GCS heartbeat every loop.

## The concepts that make it work

### One motor model, shared with RL

[`Px4Backend`][isaacflight.backends.Backend] deliberately does **not** reimplement a thrust curve
(no Pegasus `input_offset`/`input_scaling`/`zero_position`). It only reads PX4's normalized motor
outputs and emits a normalized **action** — the exact same `[-1, 1]` per-rotor contract an RL
policy emits. The runner then runs that action through the shared
[`Quadrotor.thrusts`][isaacflight.quadrotor.Quadrotor]:

```python
actuation   = backend.actuation()               # Actuation(rotor = action ∈ [-1, 1])
thrust, yaw = airframe.thrusts(actuation.rotor, dt)   # THE one motor model (identical to RL)
vehicle.apply_actuation(Actuation(rotor_thrust=thrust, body_torque=[0, 0, yaw]))
```

So SITL and RL converge on one airframe/motor model — there is no second thrust curve to keep in
sync.

### Throttle remap + motor permutation

PX4's `HIL_ACTUATOR_CONTROLS.classical_gnc.controls[i]` are `[0, 1]` throttles. The backend reorders them by
`motor_order` (PX4 motor index → airframe rotor index) and remaps `action = 2·throttle − 1`,
clamped to `[-1, 1]`. During **warmup** (before PX4 commands) it idles the motors at `−1`. In the
`sitl_hover` example `motor_order` is the identity, because the `Quadrotor` rotors are defined in
PX4's `CA_ROTOR` order — PX4 motor *i* drives rotor *i* directly.

### The NED-FRD frame boundary

The kernel is ENU-FLU; PX4 HIL is NED-FRD. The backend converts **only at the boundary** via
[`conversions`][isaacflight.conversions]: `vec_flu_frd` for accel/gyro/mag, `vec_enu_ned` for GPS
velocity, and the WMM magnetic field rotated world→body→FRD. Baro altitude is MSL so it agrees
with the HIL GPS, and the returned `LOCAL_POSITION_NED` telemetry is NED (z/vz down-positive).

!!! warning "EKF2 will not arm on perfect sensors"
    A real EKF2 rejects *perfectly constant* sensor streams as STALE/STUCK, and it cross-checks
    the magnetometer against its own WMM model. So the backend **dithers** the baro and mag and
    builds the mag field from the same world-magnetic model EKF2 expects. Relatedly, the runner's
    **read-before-commit** ordering (`read_state()` then `commit_step()`) is load-bearing — it
    keeps a physics step between the velocity latch and the accel finite-difference, so the IMU
    acceleration isn't identically zero.

### Force-at-links removed the airframe override

Early SITL had to *override* the airframe's mass and inertia to PX4's iris values, because the
lumped-wrench force model is only exact for a single rigid body. Moving to **force-at-links** (see
[Vehicle Abstraction](vehicle_abstraction.md#why-force-at-links-instead-of-one-lumped-wrench))
lets PX4 fly the **real iris USD with its own native mass/inertia** — PhysX forms roll/pitch from
the iris's own rotor-link geometry, and the override is gone.

## Running the SITL example

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES \
    uv run --group isaaclab --group sitl \
    python scripts/sitl_hover.py --headless
```

That in-tree smoke doubles as the `sitl`-tier integration test (`pytest -m sitl`); for a
public-API walkthrough of the same AUTO.TAKEOFF, see `getting-started/sitl/`.

**Prerequisites:**

- A **PX4-Autopilot checkout, prebuilt**: `make px4_sitl_default` (binary at
  `build/px4_sitl_default/bin/px4`). The example defaults to `~/src/PX4-Autopilot` — override with
  `--px4_dir`. It launches the `none_iris` model.
- **Both dependency groups**: `--group isaaclab` (Isaac Sim 5.1 / Lab 2.3) *and* `--group sitl`
  (pymavlink). Always prefix `env -u PYTHONPATH`.
- **Two free ports**: `4560` (HIL) and `14540` (GCS). Port 4560 can linger in `TIME_WAIT`
  between runs, so the example retries the bind.
- Runs headless at 250 Hz (`dt = 0.004`, PX4's lockstep IMU rate); the verdict is mirrored to
  `/tmp/isaacflight_sitl_hover.txt` (true position must climb > 0.6 m) and the PX4 log to
  `/tmp/px4_sitl_hover.log`.

!!! tip "Arming is a handshake, not a single command"
    Arm is `TEMPORARILY_REJECTED` until EKF2 settles, so the example re-issues
    `auto_takeoff_mode()` + `arm()` every ~50 steps until PX4 reports armed, then sends
    `nav_takeoff(home, 2.5)` once. Watch the `STATUSTEXT` stream to see EKF2 progress from
    "preflight" to armed.

## The SITL loop, distilled

```python
# --- setup (once) ---
transport = MavutilTransport("tcpin:localhost:4560")     # HIL link; PX4 dials in
session   = LockstepSession(HilCodec(), transport, timeout=3.0)
backend   = Px4Backend(session, HilCodec(), home=GeodeticHome(), n_rotors=4, dt=0.004)
runner    = Px4LockstepRunner(vehicle=veh, airframe=quad, sensors=[imu, gps],
                              backend=backend, step_physics=step_physics, dt=0.004)
runner.start(timeout=30.0)          # wait for PX4's first HEARTBEAT

# --- each step (runner.step) ---
state = vehicle.read_state()        # ENU-FLU; read BEFORE commit (keeps accel != 0)
vehicle.commit_step()
for s in sensors:                   # Imu, LocalPosition off the SAME PhysX motion
    backend.update_sensor(s.sensor_type, s.update(state, dt))
backend.update_state(state)

act = backend.actuation()           # runs ONE lockstep exchange; may raise LockstepTimeoutError
thrust, yaw = quad.thrusts(act.rotor, dt)                 # shared motor model
vehicle.apply_actuation(Actuation(rotor_thrust=thrust, body_torque=[0, 0, yaw]))
step_physics()                      # advance PhysX one tick; the new motion feeds the next HIL
cmd.pump()                          # keep the ~1 Hz GCS heartbeat alive so PX4 will arm
```

The lockstep gate is the crux: PX4 won't emit `HIL_ACTUATOR_CONTROLS` until it has ingested our
`HIL_SENSOR`, and `exchange` blocks (**with a deadline** → `LockstepTimeoutError`, never a hang)
for that reply. Physics and the autopilot therefore advance in exact lockstep — one HIL exchange
per PhysX tick.

## Sim2real: fly PX4 from an external controller

The examples above command PX4 themselves. The **passive rig** — the interactive
`isaacflight-sitl-launch` command — does the opposite: it runs the Isaac↔HIL↔PX4 plant loop
and *nothing else* (no verdict; it runs until you stop it), so an **external** controller
flies PX4. That same controller then flies real hardware unchanged: this is the sim2real seam.

```mermaid
flowchart LR
    C["external controller<br/>(QGC · ROS2 node)"] -->|MAVLink / uXRCE-DDS| PX4
    PX4 -->|HIL_ACTUATOR_CONTROLS| I["Isaac (passive plant)"]
    I -->|HIL_SENSOR / HIL_GPS| PX4
```

Two things change versus the lockstep examples, both required for offboard control under HIL:

- **Real-time, non-blocking HIL.** `Px4Backend(realtime=True)` uses `LockstepSession.poll`
  (drain-once, reuse the last command) instead of the blocking `exchange`, and the loop is
  paced to wall-clock — so a PX4 cycle stalled servicing a mode-switch can't deadlock the sim.
- **No commander.** The harness never arms or sends setpoints; it only keeps a GCS heartbeat
  alive and (once) applies the DDS-under-HIL params (`UXRCE_DDS_SYNCT=0`, `COM_DISARM_*=0`).

Because the plant is **source-agnostic**, either pilot works:

- **QGroundControl** over PX4's MAVLink GCS link — arm, take off, fly a mission. (Supported by
  the passive design; the DDS path below is the validated one.)
- **A ROS2 node** over **uXRCE-DDS**. isaacflight speaks no DDS: PX4 is the hub
  (`PX4 ←HIL/MAVLink→ Isaac` and `PX4 ←uXRCE-DDS→ your node`), and PX4's computed actuators
  return to Isaac on the unchanged HIL link. `--agent` launches the Micro XRCE-DDS Agent (the
  PX4↔ROS2 bridge) for you.

```bash
# passive plant + PX4 + the DDS Agent; then fly PX4 from your ROS2 node (or QGC).
# Interactive: it runs until you Ctrl-C or close the Isaac window.
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES \
    uv run --group isaaclab --group sitl \
    isaacflight-sitl-launch --agent
```

`scripts/direct_actuator_test.sh` drives the whole loop unattended (harness + a controller +
a setpoint stream + a settle verdict). The controller is an overridable env var, so it flies
*your* node — e.g. direct-actuator (`ActuatorMotors`) motor-level control round-tripping through
PX4's arm/saturation gate, back over HIL, into Isaac.

## Where to go next

- **[Vehicle Abstraction](vehicle_abstraction.md)** — the vehicle/actuation/sensor contract SITL rides on.
- **[Traditional Estimation & Control](trad_ec.md)** — flying the same craft with an in-process controller.
- **[RL Control Policies](rl_policies.md)** — the non-blocking, batched execution model SITL is contrasted with.
