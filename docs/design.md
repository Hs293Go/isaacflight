# Design: the kernel and the two runners

Why isaacflight is shaped the way it is: the kernel contracts, the execution-model
split, and the three lineages it distills. The [README](index.md) stays user-facing;
this page is the rationale.

## The kernel (torch-native, Isaac-Lab-first)

The kernel is torch + ABCs — it imports without booting the sim (torch alone, no
`isaaclab` at module load; Isaac types appear only under `TYPE_CHECKING`), so the
contracts stay testable and the Isaac Lab layer (Articulation vehicle, vectorized
runner) implements them. Isaac Lab is torch end-to-end, so there is **no NumPy
backend and no twin to maintain** — the numpy analytic twin stays in the `isaacrace`
MWE, where "train fast in numpy, validate on GPU" earns its keep.

| concept                | module                 | role                                                                                                          |
| ---------------------- | ---------------------- | ------------------------------------------------------------------------------------------------------------- |
| Sim lifecycle          | _(discipline)_         | boot the app before importing Isaac; **all stage edits before `world.reset()`**; play/stop timeline           |
| State + frames         | `state`, `conversions` | ENU-FLU world / FRD-NED body; **torch-native, batched** frame bridge                                          |
| Vehicle = Articulation | `vehicle`              | floating base + rotors + optional arm joints; tensor API; racer = no-joints degenerate case                   |
| Sensor                 | `sensors`              | physics-rate (IMU/GPS/baro/mag) + render-rate (camera/lidar), update-at-rate, batch-capable                   |
| Backend                | `backends`             | a **control source** — SITL · RL · manual — state+sensors → `Actuation`                                       |
| Actuation              | `actuation`            | **rotors AND joints** (generalizes Pegasus's rotor-only `input_reference()`)                                  |
| Airframe               | `quadrotor`, `motor`   | rotor command → per-rotor thrust via the pluggable `Motor` (+ yaw couple, optional `BodyDrag`); allocation lives in `PDController` |
| Task                   | `task`, `tasks`        | obs / reward / termination / reset; one vehicle hosts many tasks (`HoverTask` is the reference)               |
| Runner                 | `runners`              | drives the loop — **the two-runner split** below                                                              |

Everything is **batch-native** (leading `num_envs` dim) from line one — the trait
quadsim/Pegasus lack and isaac-drone-racing supplies.

## The two-runner architecture (the backend stress test's verdict)

The `Backend`/`Vehicle`/`State`/`Sensor` **data contract** unifies SITL, racing, and
manipulation. The **execution model** does not, and shouldn't:

- **`LockstepRunner`** — single-vehicle, _blocking_, wall-clock, for SITL
  (PX4/ArduPilot). The MAVLink lockstep round-trip (and its hang risk) lives **here
  and only here**.
- **`VectorizedRunner`** — many-env, _non-blocking_, as-fast-as-possible, for batched
  RL (racing + manipulation). Realized by `lab.LabVectorizedEnv` over Isaac Lab's
  `DirectRLEnv`; never blocks on an external process. (The trainer supplies actions,
  so there is no `Backend` object here — the policy _is_ the backend, outside the
  env.)

They share every kernel object — `Vehicle`, `State`, `Sensor`, `Backend`,
`Actuation` — and differ only in the loop. So SITL is unchanged, parallel RL never
inherits the lockstep hang, and the vehicle/sensor/backend definitions are written
once.

The split is also the right *device* split, by measurement (see
[benchmarks](benchmarks.md)): CUDA is launch-overhead-bound below ~1024 envs, and
single-env work runs 2–4× faster on CPU — so the lockstep lane stays on CPU while the
vectorized lane earns the GPU.

## Where it came from

`isaacflight` is the distilled, reusable kernel that emerged from three lineages:

- **Pegasus Simulator** — the clean `Vehicle / Sensor / Backend` composition shape
  (and the PX4/ArduPilot SITL backends), but a Kit GUI extension on the deprecated
  `dynamic_control` API, single-vehicle and callback-driven.
- **quadsim** — Pegasus extracted into a headless, pip-packaged form, plus a first RL
  layer — but still on the old substrate (dc, single-env, scipy).
- **isaac-drone-racing (IDR)** — GPU-parallel `DirectRLEnv` (~257k steps/s), the
  modern tensor API, the backend-agnostic frame `conversions`, the bit-for-bit
  analytic-twin/parity discipline, and batch-native everything — but narrow (one
  rigid-body racer, racing only).

isaacflight takes **quadsim's breadth** (the vehicle/sensor/backend shape, SITL, an
articulated vehicle) and **IDR's depth** (parallel, modern API, batch-native), on
**Isaac Lab's `Articulation`**, so it spans **free-flyer racing _and_ aerial
manipulation** under one shape.

## Deliberately out of scope

The airframe owns only the rotor command → thrust map (the pluggable `Motor`) and
force composition; rigid-body **dynamics is never hand-rolled** — the GPU-parallel
Isaac articulation is the plant, and PhysX integrates. Dynamics is commodity; the
moat is the integration (three control paradigms on one contract) and the
aerial-manipulation niche (a floating-base Articulation with actuated joints — the
case rigid-free-flyer RL incumbents don't target).

## Status

The kernel contracts (ABCs), the batch-native `State`/`Actuation`, the battle-tested
`conversions`, and the reference `Quadrotor` airframe + `HoverTask`/`RaceTask` are
in, with the Isaac Lab layer live and verified: `lab.ArticulationVehicle` (batched
`State` read + rotor-wrench / joint apply over the tensor API) and
`lab.LabVectorizedEnv` (the kernel composed into a `DirectRLEnv` that trains
GPU-parallel). Verified end-to-end: the Isaac-free import boundary (by test); a
live-sim vehicle boot-smoke (hover holds, zero-thrust falls, NED frames correct);
racing parity with isaac-drone-racing on its own evaluation protocol; and PX4 SITL
flying the Isaac drone to a stable hover. Next: the aerial-manipulation task family
over the same contracts.
