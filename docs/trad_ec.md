# Traditional Estimation & Control

Before any policy is trained, isaacflight can fly a quadrotor the *classical* way: estimate the
vehicle's state from noisy sensors, then close a geometric control loop to a setpoint. This is
the stack that produces the `classical_nav` demo — tracking a closed min-snap saddle circuit — and it's
the reference every RL policy is measured against.

```mermaid
flowchart LR
    V["Vehicle"] -->|true State| SEN["Imu · LocalPosition<br/>(noisy)"]
    SEN -->|accel, gyro, pos| E["Eskf<br/>(estimator)"]
    E -->|estimated State| C["ClassicalControllerBackend"]
    C -->|Actuation| V
```

!!! abstract "The pedagogical point"
    The controller flies on the **estimate**, never on ground truth. Estimation and control are
    two separable, testable pieces joined only by a `State` — swap the ESKF for a different
    filter, or the PD controller for an INDI law, without touching the other.

## The estimator — [`Eskf`][isaacflight.classical_gnc.eskf.Eskf]

An **error-state Kalman filter** (15-D) that fuses a high-rate IMU with a low-rate position fix.
The nominal state it tracks is position, orientation, velocity, and the accelerometer/gyroscope
biases; the *error* state it actually filters is the 15-vector
$[\delta p,\ \delta\theta,\ \delta v,\ \delta b_a,\ \delta b_g]$.

```python
from isaacflight import Eskf, EskfConfig

eskf = Eskf(position=init_pos, attitude=init_quat, device="cuda:0",
            config=EskfConfig(position_meas_std=0.5))   # GPS std [m]

eskf.predict(imu.accel, imu.gyro, dt)   # strapdown propagation from the IMU (every step)
eskf.update_position(gps.position)      # innovation/gain correction from a position fix
est = eskf.state()                      # the estimated State the controller consumes
```

- **`predict`** does strapdown propagation directly from the [`Imu`][isaacflight.sensors.Imu]
  output (body specific force + body rate) and advances the covariance through analytic
  Jacobians. Discrete process noise is `density² · dt`.
- **`update_position`** folds in an ENU position fix from
  [`LocalPosition`][isaacflight.sensors.LocalPosition] with the standard EKF innovation → gain →
  covariance update, injecting the correction back onto the nominal state.

!!! note "Two deliberate simplifications"
    - **Gravity is not estimated.** Unlike Solà's canonical formulation, the ENU gravity vector
      is a fixed constant, so there is no $\delta g$ block — the error state is 15-D, not 18-D.
    - **Yaw is unobservable** from IMU + position alone (no heading reference). That is fine for
      hover, which never commands a yaw, but it's the reason a magnetometer/heading source is
      needed for anything that turns. The ESKF is currently single-instance (single vehicle /
      SITL); a batched version is future work.

## The controller — [`ClassicalControllerBackend`][isaacflight.classical_gnc.control.ClassicalControllerBackend]

A two-loop geometric controller (Lee et al.): an outer position/velocity loop picks a desired
thrust and attitude; an inner attitude loop drives the SO(3) error to zero. It is a `Backend`,
so it consumes a `State` and emits an `Actuation`:

```python
from isaacflight import ClassicalControllerBackend

ctl = ClassicalControllerBackend(
    rotor_x=(-0.1008, 0.1008, -0.1008, 0.1008),   # body-FLU rotor offsets [m]
    rotor_y=(-0.0766, -0.0766, 0.0766, 0.0766),
    mass=mass, dt=0.01, inertia=inertia,           # mass & inertia read live from the USD
    position=(0.0, 0.0, 1.5),                      # ENU setpoint
)

ctl.update_state(est)          # feed it the estimate
act = ctl.actuation()          # -> Actuation(rotor_thrust=..., body_torque=[0,0,τ_yaw])
```

### The idea worth internalizing: inertia-aware, airframe-independent gains

The inner loop does **not** command a torque directly. It computes a desired angular
*acceleration* from the attitude/rate error, then converts it to a torque through the body
inertia plus the gyroscopic term:

```python
ang_acc = -kr * e_rot - kw * state.angular_velocity          # desired angular acceleration
torque  = inertia * ang_acc + cross(ω, inertia * ω)          # I·α + ω × (I·ω)
```

Because the gains multiply an *acceleration*, `kr` has units of **1/s²** and `kw` of **1/s** —
they are pure frequencies. The consequence is the whole point:

!!! tip "The same gains hold a 0.5 kg racer and a heavier craft"
    Raw torque gains tuned for one airframe blow up a lighter one. By expressing the loop as a
    frequency and letting the inertia do the unit conversion, `ClassicalControllerBackend`'s gains are
    **airframe-independent**. Don't regress this by folding inertia back into the gains.

The outer loop adds a gravity feed-forward and a *banded* integrator (integrate only within a
radius of the target, with an anti-windup clamp). The final step is **allocation**: a pinv mixer
maps `[F_z, τ_x, τ_y]` to per-rotor thrusts (force-at-links — see
[Vehicle Abstraction](vehicle_abstraction.md#actuation-and-the-force-model-that-matters)), while
yaw stays a separate body couple in `body_torque`.

## The math foundation

Both pieces stand on two small, batch-native libraries:

- **[`so3`][isaacflight.so3]** — the rotation library, a branchless (per-element `torch.where`,
  so it vmaps and runs on GPU) port of a C++ Eigen library. Its convention is the load-bearing
  part: quaternions are `(x, y, z, w)`, and a quat/matrix is the **active body→world** rotation
  (`quat_rotate(q, v_body) == v_world`). It covers angle-axis↔quat (Ceres exp/log), matrix↔quat
  (Shoemake), Rodrigues, aerospace **ZYX** euler↔quat, and quaternion double-cover
  canonicalization.

  ```python
  from isaacflight import so3
  v_world = so3.quat_rotate(q, v_body)     # active rotation
  q       = so3.euler_to_quat(rpy)         # (roll, pitch, yaw) ZYX → body→world quat
  ```

- **[`conversions`][isaacflight.conversions]** — the frame bridge that `State`'s NED-FRD
  accessors call: `vec_enu_ned`, `vec_flu_frd`, `quat_aero_isaac` (self-inverse), and the
  `(w,x,y,z)↔(x,y,z,w)` reorder at the Isaac boundary. **ENU-FLU lives in the kernel; NED-FRD
  appears only at the autopilot edge** — these are the only functions that cross it.

## The worked example — `classical_nav`

The `classical_nav` example ties the loop together at 100 Hz (`dt = 0.01`). The key move is that the
controller sees the **estimate**, while metrics are scored on **truth**:

```python
for _ in range(steps):
    veh.commit_step()
    truth = veh.read_state()                       # honest state — metrics only
    imu_m = imu.update(truth, dt)                  # synthesize a (noisy) IMU sample
    gps_m = gps.update(truth, dt)                  # synthesize a (noisy) GPS fix (or None)

    eskf.predict(imu_m.accel[0], imu_m.gyro[0], dt)
    if gps_m is not None:
        eskf.update_position(gps_m.position[0])
    est = eskf.state()                             # what the controller is allowed to see

    ctl.update_state(est)
    veh.apply_actuation(ctl.actuation())           # State → Actuation → vehicle
    robot.write_data_to_sim(); sim.step(); robot.update(dt)
```

The demo flies a closed **min-snap saddle circuit** (two Split-S loops on a figure-8) and scores
how tightly the flown path **hugs the reference** `r(t)` — position-error RMS and max over the
whole lap (no waypoint legs, no "steady-state" window). Run it with `--no-estimator` to close the
loop on the *true* state instead of the ESKF estimate — the PD control ceiling, free of estimator
noise:

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES \
    uv run --group isaaclab python -m isaacflight.examples.classical_nav --headless
```

## Where to go next

- **[Vehicle Abstraction](vehicle_abstraction.md)** — the `State` / `Actuation` contract this loop rides on.
- **[RL Control Policies](rl_policies.md)** — replacing the hand-tuned controller with a trained policy.
- **[Integration with SITL](sitl_integration.md)** — replacing *both* with a real PX4 autopilot.
