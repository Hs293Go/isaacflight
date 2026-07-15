# Vehicle Abstraction

Everything in isaacflight — a racing quadrotor, a PX4-flown iris, an aerial
manipulator with an arm — is **one Isaac Lab `Articulation`** seen through a
small, batch-native contract. This page explains that contract: how you read a
vehicle's state, how you push forces onto it, and the force model that lets the
same code fly a racer _and_ a payload-carrying manipulator.

!!! abstract "The one rule to remember" A vehicle is a **floating base + rotors
(+ optional arm joints)**, and every quantity carries a leading `num_envs`
dimension. A free-flyer racer is just the no-joints case; a manipulator adds
joints. One shape, from one env to ten thousand.

## The composition

isaacflight follows the Pegasus `Vehicle / Sensor / Backend` shape, made
batch-native:

```mermaid
flowchart LR
    B["Backend<br/>(RL policy · PD controller · PX4 SITL)"] -->|Actuation| V["Vehicle<br/>(Articulation)"]
    V -->|State| S["Sensor<br/>(IMU · GPS · ...)"]
    S -->|measurements| B
    V -->|State| B
```

- **[`Vehicle`][isaacflight.vehicle.Vehicle]** — reads batched
  [`State`][isaacflight.state.State] off the physics tensor view and applies an
  [`Actuation`][isaacflight.actuation.Actuation].
- **[`Sensor`][isaacflight.sensors.Sensor]** — turns true state into (optionally
  noisy) measurements at a rate.
- **`Backend`** — the _control source_ (a policy, a classical controller, or an
  autopilot). It consumes state + measurements and emits an `Actuation`. See
  [Traditional Estimation & Control](trad_ec.md), [RL Policies](rl_policies.md),
  and [SITL](sitl_integration.md) for the three flavors.

The kernel defines these as torch-only ABCs that import **without booting
Isaac**; the concrete
[`ArticulationVehicle`][isaacflight.lab.vehicle.ArticulationVehicle] in the
`lab` layer implements `Vehicle` over a real Isaac `Articulation`.

## State — one world frame, one autopilot frame

[`State`][isaacflight.state.State] is a dataclass of torch tensors, stored in
**ENU-FLU** (the Isaac-native, RL-facing convention) and exposing **NED-FRD**
accessors (the autopilot/SITL boundary) computed on read:

```python
@dataclass
class State:
    position: Tensor            # (..., 3) ENU world position
    attitude: Tensor            # (..., 4) quaternion [x, y, z, w], FLU body → ENU world
    linear_velocity: Tensor     # (..., 3) world velocity (ENU)
    angular_velocity: Tensor    # (..., 3) body angular velocity (FLU)
    linear_acceleration: Tensor # (..., 3) world acceleration (ENU)

    def position_ned(self): ...        # NED position
    def attitude_ned_frd(self): ...    # quaternion [x,y,z,w], FRD body → NED world
    def euler_ned_frd(self): ...       # aerospace roll / pitch / yaw
```

!!! note "Two conventions you must not mix up" - **Quaternions are
`(x, y, z, w)`** (scipy / Isaac-after-conversion order). Isaac's raw
articulation quats are `(w, x, y, z)` — converted at the boundary by
[`conversions`][isaacflight.conversions]. - **ENU-FLU stays inside** the kernel
and the RL runner; **NED-FRD appears only** where an autopilot does. The
accessors are the only bridge, so nothing hand-rolls a frame flip.

The rotation math under all of this is [`so3`][isaacflight.so3] and the frame
bridge is [`conversions`][isaacflight.conversions] — both covered in
[Traditional Estimation & Control](trad_ec.md).

## The Vehicle contract

```python
class Vehicle(ABC):
    def read_state(self) -> State: ...                    # batched ENU-FLU snapshot
    def apply_actuation(self, actuation: Actuation): ...  # rotor forces + joint efforts
    def reset(self, env_ids=None): ...                    # per-env pose/vel/joint reset
```

`read_state` is **pure** — it snapshots the tensor view and finite-differences
acceleration against a baseline latched by `commit_step()` once per step. So a
snapshotted `State` never mutates under you across a physics step, and the accel
term is honest.

## Actuation — and the force model that matters

[`Actuation`][isaacflight.actuation.Actuation] is what a backend emits each
step. Its fields let you drive rotors **and** an arm, but the field that carries
the design is `rotor_thrust`:

| field                             | meaning                                                                                                    |
| --------------------------------- | ---------------------------------------------------------------------------------------------------------- |
| `rotor_thrust`                    | **(favored)** per-rotor thrust [N], applied as a +z force **at each rotor link**                           |
| `body_torque`                     | body-FLU couple at the base — the **yaw reaction** a +z force can't make                                   |
| `body_force`                      | body-FLU force at the base COM (drag / ground contact)                                                     |
| `wrench`                          | a `(force, torque)` applied **directly** at the base, bypassing rotors (effectiveness / controller models) |
| `rotor`                           | _(deprecated)_ normalized command lumped into a single-body wrench by an external plant                    |
| `joint_effort` / `joint_position` | arm joint targets (manipulator); `None` for free-flyers                                                    |

!!! abstract "Rotors _and_ joints — why `Actuation` isn't just a rotor list"
Pegasus's `input_reference()` is a list of rotor speeds; it cannot express an
aerial manipulator's arm. `Actuation` generalizes it into **one command over all
of a vehicle's actuators** — the **rotor** channel (`rotor_thrust` + the
`body_torque` yaw couple) _and_ the **arm** channel (`joint_effort` _or_
`joint_position`, driven straight onto the `Articulation` joints). A free-flyer
racer leaves the joint fields `None` (the no-joints case); a manipulator fills
them (the full case). Same dataclass, same `apply_actuation`, so **one backend
commands the body and the arm together** — the case the rotor-only incumbents
can't reach.

### Why "force at links" instead of one lumped wrench

Isaac Lab's batch API `set_external_force_and_torque(forces, torques, body_ids)`
is **COM-based** — it applies a force/torque at a body's center of mass, with no
offset positions. In a batched (tensor-API) world there are exactly two ways to
produce each rotor's roll/pitch moment:

=== "Lumped wrench (fallback)"

    Sum the rotor thrusts into **one** body wrench at the COM — collective
    $F_z = \sum T_i$ and torque $\tau = \sum r_i \times F_i$.

    - Exact **only for a single rigid body**.
    - Needs an **explicit inertia**: on a multi-body USD (base + jointed rotor links) it
      actuates only the root, so the rotor links flop and the craft tumbles.
    - Historically forced a mass/inertia *override* to fly PX4's iris.

=== "Force at links (favored)"

    Apply each rotor's thrust as a +z force **at that rotor's own link**, and let PhysX form
    $r \times F$ from the link geometry. Only the **yaw reaction** is a pure couple
    ($\tau_z = -\sum \mathrm{yaw}_i\,(\kappa T_i + I_\text{rotor}\,\dot\omega_i)$), carried by
    `body_torque`.

    - Flies the **iris with its own native mass/inertia — no override**.
    - Handles **off-COM payloads** (an aerial manipulator's arm/load) for free.
    - Batch-native: one `set_external_force_and_torque` call over all rotor-link ids.

Both reference lineages (IDR's classical plant, Pegasus's `Multirotor`) apply
thrust at rotor positions — the lumped $\sum r\times F$ wrench is the deviation,
and **force-at-links is the design**. The lumped path survives only as the
single-body / effectiveness-model fallback.

!!! tip "How `ArticulationVehicle` routes it" `apply_actuation` picks the path
automatically: if the USD exposes rotor links (`find_bodies("rotor.*")` is
non-empty) it does force-at-links + the body yaw couple; otherwise it falls back
to the lumped `wrench`. A `rotor_xy` order-assert verifies the USD rotor-link
order matches your airframe geometry — catching a silent roll/pitch/yaw
scramble.

## Backend — one contract, three control sources

A **`Backend` is a control source**: give it the batched `State` (and, if it
needs them, sensor measurements) and it returns the `Actuation` to apply this
step. That single seam is what lets a hand-tuned controller, a learned policy,
and a real autopilot fly the _same_ vehicle:

```python
class Backend(ABC):
    def update_state(self, state: State) -> None: ...            # latch the latest State
    def update_sensor(self, sensor_type: str, data) -> None: ... # optional: IMU / GPS / ... (SITL)
    def actuation(self) -> Actuation: ...                        # State (+ sensors) → Actuation
    def reset(self, env_ids=None) -> None: ...
```

Three concrete control sources realize it. They differ only in _what turns state
into a command_ — never in the data contract:

| control source                                             | backend        | how `actuation()` produces the command                                                                      | blocks?                            |
| ---------------------------------------------------------- | -------------- | ----------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| **Traditional** ([trad_ec](trad_ec.md))                    | `ClassicalControllerBackend` | a cascaded geometric SE(3) law on `State` (or an `Eskf` estimate) → `rotor_thrust` + the yaw `body_torque`  | no                                 |
| **Reinforcement learning** ([rl_policies](rl_policies.md)) | _the policy_   | one forward pass of the trained network on the observation → per-rotor command                              | no                                 |
| **Real autopilot / SITL** ([sitl](sitl_integration.md))    | `Px4Backend`   | encode state + sensors into a MAVLink HIL exchange with PX4 / ArduPilot; decode the returned motor commands | **yes** — the autopilot round-trip |

Because the contract is identical, everything _around_ a backend — the
estimator, the reward, the mission, the reset — is untouched when you swap one
for another. `ClassicalControllerBackend` and `Px4Backend` subclass `Backend` directly;
`update_sensor` is the one method only the autopilot overrides (a controller or
policy on ground-truth state ignores it, and the base class no-ops it).

!!! note "The one that doesn't subclass `Backend`: the batched RL policy" In the
vectorized runner the trainer feeds actions to the env directly, so **the policy
plays the backend's role from _outside_ the env** rather than as a `Backend`
object. That is the deliberate [two-runner split](design.md): the blocking
autopilot round-trip (`Px4Backend`) lives in a single-vehicle `LockstepRunner`,
the non-blocking policy in the many-env `VectorizedRunner` — same `State` in,
same `Actuation` out, only the execution model differs.

## Airframes, rotors, and motors

!!! warning "`Quadrotor` is an _airframe_, not a vehicle — you use both, not one
or the other" Don't read `ArticulationVehicle` and `Quadrotor` as two vehicle
types to choose between. (The Pegasus / isaac-drone-racing lineage had a
`Quadrotor` _vehicle_; isaacflight's `Quadrotor` is a different thing that
reuses the name.) They are two **layers** that compose:

|                                                                      | is a…                      | owns                                                           | you reach for it to…                                             |
| -------------------------------------------------------------------- | -------------------------- | -------------------------------------------------------------- | ---------------------------------------------------------------- |
| [`ArticulationVehicle`][isaacflight.lab.vehicle.ArticulationVehicle] | **`Vehicle`** — the body   | the Isaac `Articulation` tensor view                           | read `State`, apply an `Actuation` onto PhysX                    |
| [`Quadrotor`][isaacflight.quadrotor.Quadrotor]                       | **airframe** — a component | rotor geometry + the pluggable `Motor` (+ optional `BodyDrag`) | turn a normalized command into per-rotor thrust + the yaw couple |

The step loop chains them: a backend's action → `Quadrotor.thrusts()` → an
`Actuation` → `ArticulationVehicle.apply_actuation()`. One `Articulation` and
one airframe per vehicle — never a choice between them.

The airframe is **data-driven**: a `conf/airframe/<name>.yaml` loads into an
[`AirframeCfg`][isaacflight.airframe.AirframeCfg], and `build_quadrotor`
assembles the geometry + motor model. Selecting an airframe swaps the whole
craft — USD mesh, rotor geometry, and inertia.

[`Quadrotor`][isaacflight.quadrotor.Quadrotor] owns the geometry and a pluggable
[`Motor`][isaacflight.motor.Motor]; it is **not** a mixer — it turns a per-rotor
command into per-rotor thrust plus the yaw couple:

```python
thrust, yaw = quad.thrusts(action, dt)   # action in [-1, 1] per rotor → (thrust[N], yaw[N·m])
```

!!! note "The command convention: action ∈ [−1, 1]" Throttle is
`0.5·(action + 1)` ∈ [0, 1]. [`InstantMotor`][isaacflight.motor.InstantMotor] is
an ideal linear curve; [`LaggedMotor`][isaacflight.motor.LaggedMotor] adds
first-order spin-up lag and the motor's yaw reaction, and is tuned so
**`action = 0` ≈ hover** (a quadratic `thrust = max_thrust · w²` with the spin
state initialized to `w = 0.5`).

## Sensors

A [`Sensor`][isaacflight.sensors.Sensor] maps true `State` → a measurement at
`update_rate` (0 = every step), returning `None` between due times:

- [`Imu`][isaacflight.sensors.Imu] — body specific force + body rate. At rest it
  reads `(0, 0, +g)` in the body frame (the classic accelerometer sign), exactly
  what an estimator expects.
- [`LocalPosition`][isaacflight.sensors.LocalPosition] — a GPS-like ENU position
  fix.

Both take `num_envs` at construction and can add white noise + a first-order
Gauss-Markov bias

- a turn-on bias via their `*NoiseConfig`, so an estimator has something real to
  fight.

## Putting it together

A minimal open-loop hover — construct a vehicle, command per-rotor hover thrust
force-at-links, read the resulting state (batch dim `num_envs = 1` here; RL runs
thousands):

```python
import torch
from isaacflight import Actuation
from isaacflight.lab.vehicle import ArticulationVehicle

# after sim.reset() has populated the physics tensor views:
n = robot.num_instances
mass = float(robot.root_physx_view.get_masses().sum(dim=-1)[0])
hover = mass * 9.81 / 4.0                       # per-rotor hover thrust [N]

veh = ArticulationVehicle(robot, env_origins=torch.zeros(n, 3, device=robot.device),
                          dt=0.01, body_name="body")

for _ in range(steps):
    veh.commit_step()                           # latch v for the accel finite-diff
    cmd = torch.full((n, 4), hover, device=robot.device)   # (num_envs, n_rotors) [N]
    veh.apply_actuation(Actuation(rotor_thrust=cmd))        # force-at-links
    robot.write_data_to_sim(); sim.step(); robot.update(0.01)

state = veh.read_state()                        # batched ENU-FLU State
altitude = state.position[:, 2]                 # (num_envs,)
```

Swap the constant `cmd` for a controller and you have the classical stack; swap
it for a policy and you have RL; feed it from PX4 and you have SITL — all
through this one `Actuation` contract.

## Where to go next

- **[Traditional Estimation & Control](trad_ec.md)** — the PD controller and the
  ESKF that fly a hover without a policy.
- **[RL Control Policies](rl_policies.md)** — training a policy over thousands
  of these vehicles in parallel.
- **[Integration with SITL](sitl_integration.md)** — flying this vehicle from a
  real PX4 autopilot.
