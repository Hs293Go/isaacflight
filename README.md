# isaacflight

A GPU-parallel, **Isaac Lab-shaped** flight + **aerial-manipulation** framework
kernel. One batch-native `Vehicle / Sensor / Backend` contract, applied to
**classical control, reinforcement learning, and real-autopilot SITL** —
thousands of environments at once.

## Key Features

We make use of Isaac Lab's parallel simulation machinery to serve **three
control paradigms**:

### 1 · Tune classical controllers in parallel

> Think
> [SimuLink parsim](https://www.mathworks.com/help/simulink/slref/parsim.html),
> but made for isaacsim models or analytic plants written in Python

![16 drones flying a closed 3D saddle circuit in parallel, coloured by tracking RMS](docs/media/saddle.gif)

`classical_sweep` examines **4096 vectors consisting of ESKF and PD controller
gains at once**. Every drone tracks the same min-snap **saddle circuit** -- a
closed 3D racing lap of two Split-S half-loops -- on the GPU articulation plant,
scored by how tightly it follows the reference
(position-error RMS). The best parameters are transferred straight back to the
single-drone `classical_nav` demo, showing that with a stiff `kp` and a
responsive-`R` estimate, the **best tuning hugs the circuit to ~9 cm RMS**. We demonstrate that when we rewrite classical estimators and controllers
in **torch-native, batch-aware** form, we can **sweep the entire parameter space
on a single GPU** and find the best parameters in minutes. See:
`src/isaacflight/examples/classical_{sweep,nav}.py`

### 2 · Train RL policies in parallel

![racing — a policy threading the gate course](docs/media/race.gif)

**Racing**: We replicate
[isaac-drone-racing](https://github.com/Hs293Go/isaac-drone-racing)'s
Isaac-based implementation of
[TU Delft's optimal end-to-end RL racing drone controller with domain randomization](https://github.com/tudelft/optimal_quad_control_RL/tree/icra2025),
and overcome its main limitation --- basic Isaac Sim only supports a single
environment, so the RL training is **single-env** and slow. Isaacflight builds
upon Isaac Lab, batches the environment to **4096 environments on a single
GPU**, and trains a policy in approximately 5 minutes on a single NVIDIA RTX3080
GPU. The policy traverses **27 gates / 100 % survival (no collision)**.

![perception-aware tracking of a drifting target](getting-started/rl/media/track_drift.gif)

**Perception-aware tracking**: We use RL to solve the
[PAMPC](https://github.com/uzh-rpg/rpg_mpc) problem, where a quadrotor orbits a
target while keeping it in the camera's field of view. The policy achieves
**0.18 m radial error and maintains 100 % FOV at 0.5 m/s tangential drift**.

Perception-aware tracking is an **instructive example** of how to implement a
new task in Isaacflight. It lives in
[`getting-started/rl/`](getting-started/rl/) alongside a simpler hover task.
These examples follow a coherent pattern: the RL task obeys the `Task` ABC. When
you add a new task, you only need to implement batched `observation`, `reward`,
`done`, `reset`, and the observation width `OBS_DIM`

> [!NOTE]
>
> The `Task` ABC is part of our Isaac-free kernel on our public API. You can
> implement a new task and test it without booting Isaac Lab.

```python
import torch
from isaacflight import State, Task

class HoldTask(Task):
    """Fly to a target and hold it, batched over every env."""

    OBS_DIM = 10  # the runner sizes the observation space from THIS

    def __init__(self, num_envs, device, target=(0.0, 0.0, 1.5)):
        self._target = torch.tensor(target, device=device)

    def observation(self, state: State) -> torch.Tensor:      # -> (num_envs, OBS_DIM)
        rel = self._target - state.position
        return torch.cat([rel, state.linear_velocity, state.attitude], dim=-1)

    def reward(self, state: State) -> torch.Tensor:
        # POSITIVE-dominant -- the one rule that decides convergence. NOT -dist:
        # an all-negative reward + crash-termination makes DYING optimal (a
        # terminated step stops accruing loss), so PPO learns to crash on spawn.
        dist = torch.linalg.norm(self._target - state.position, dim=-1)
        proximity = 1.0 - torch.tanh(dist / 0.8)   # (0, 1], steep near the goal
        return 0.5 + 2.0 * proximity               # alive bonus + proximity

    def done(self, state: State) -> torch.Tensor:             # crashed | diverged
        grounded = state.position[..., 2] < 0.1
        far = torch.linalg.norm(self._target - state.position, dim=-1) > 8.0
        return grounded | far

    def reset(self, env_ids=None) -> None:
        pass  # no per-episode task state here; the env writes the spawn pose
```

Then, follow our dependency-injection pattern, and pass the task class (or a
richer factory function with signature `(num_envs, device) -> Task`) to the
runner via the `task_factory` field of `LabVectorizedEnvCfg`. Then construct the
`LabVectorizedEnv`, itself being a subclass of Isaac Lab's `DirectRLEnv`, and
wrap it for `rsl_rl` training:

```python
from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

cfg = LabVectorizedEnvCfg()
cfg.scene.num_envs = 4096
cfg.task_factory = HoldTask   # Terse, class-only version
# Factory function allows further customization of the task at construction time
cfg.task_factory = lambda n, d: HoldTask(n, d, hold_duration=1)

env = LabVectorizedEnv(cfg)  # a DirectRLEnv, 4096 envs on the GPU
# wrap for rsl_rl and train PPO exactly as you would any DirectRLEnv:
runner = OnPolicyRunner(RslRlVecEnvWrapper(env), agent_cfg.to_dict(), log_dir, device)
runner.learn(num_learning_iterations=300)
```

In short, using isaacflight for RL is a **three-step process**:

- Subclass `Task` to implement your task's observation, reward, done, and reset.
- Assign your task class (or factory) to `LabVectorizedEnvCfg.task_factory`.
- Construct a `LabVectorizedEnv`, wrap it for Isaac Lab using `OnPolicyRunner` /
  `RslRlVecEnvWrapper`, and train.

The full examples in `getting-started/rl/` additionally fill in the boot, the
PPO agent config, and checkpointing.

### 3 · Fly a real autopilot in the loop (SITL)

_(demo capture coming)_ — PX4 / ArduPilot driven over **MAVLink lockstep**,
flying the _same_ `Vehicle` / `Sensor` contract as the RL and classical stacks.
The blocking round-trip (and its hang risk) is quarantined in one runner, so
parallel RL never inherits it. → `getting-started/sitl/`

> Every headline above is an **Isaac-free, dump-driven** matplotlib animation —
> reproducible, headless, re-styleable, and annotated with the authoritative
> metrics. See [`docs/visualization.md`](docs/visualization.md) for the policy
> behind them.

## The kernel (torch-native, Isaac-Lab-first)

The kernel is torch + ABCs — it imports without booting the sim (torch alone, no
`isaaclab` at module load; Isaac types appear only under `TYPE_CHECKING`), so
the contracts stay testable and the Isaac Lab layer (Articulation vehicle,
vectorized runner) implements them. Isaac Lab is torch end-to-end, so there is
**no NumPy backend and no twin to maintain** — the numpy analytic twin stays in
the `isaacrace` MWE, where "train fast in numpy, validate on GPU" earns its
keep.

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

Everything is **batch-native** (leading `num_envs` dim) from line one — the
trait quadsim/Pegasus lack and IDR supplies.

## The two-runner architecture (the backend stress test's verdict)

The `Backend`/`Vehicle`/`State`/`Sensor` **data contract** unifies SITL, racing,
and manipulation. The **execution model** does not, and shouldn't:

- **`LockstepRunner`** — single-vehicle, _blocking_, wall-clock, for SITL
  (PX4/ArduPilot). The MAVLink lockstep round-trip (and its hang risk) lives
  **here and only here**.
- **`VectorizedRunner`** — many-env, _non-blocking_, as-fast-as-possible, for
  batched RL (racing + manipulation). Realized by `lab.LabVectorizedEnv` over
  Isaac Lab's `DirectRLEnv`; never blocks on an external process. (The trainer
  supplies actions, so there is no `Backend` object here — the policy _is_ the
  backend, outside the env.)

They share every kernel object — `Vehicle`, `State`, `Sensor`, `Backend`,
`Actuation` — and differ only in the loop. So SITL is unchanged, parallel RL
never inherits the lockstep hang, and the vehicle/sensor/backend definitions are
written once.

## Where it came from

`isaacflight` is the distilled, reusable kernel that emerged from three
lineages:

- **Pegasus Simulator** — the clean `Vehicle / Sensor / Backend` composition
  shape (and the PX4/ArduPilot SITL backends), but a Kit GUI extension on the
  deprecated `dynamic_control` API, single-vehicle and callback-driven.
- **quadsim** — Pegasus extracted into a headless, pip-packaged form, plus a
  first RL layer — but still on the old substrate (dc, single-env, scipy).
- **isaac-drone-racing (IDR)** — GPU-parallel `DirectRLEnv` (~257k steps/s), the
  modern tensor API, the backend-agnostic frame `conversions`, the bit-for-bit
  analytic-twin/parity discipline, and batch-native everything — but narrow (one
  rigid-body racer, racing only).

isaacflight takes **quadsim's breadth** (the vehicle/sensor/backend shape, SITL,
an articulated vehicle) and **IDR's depth** (parallel, modern API,
batch-native), on **Isaac Lab's `Articulation` + contrib plant**, so it spans
**free-flyer racing _and_ aerial manipulation** under one shape.

## Status

The kernel contracts (ABCs), the batch-native `State`/`Actuation`, the
battle-tested `conversions`, and the reference `Quadrotor` airframe + `HoverTask`
are in — and the **first-class Isaac Lab layer is live and verified**:
`lab.ArticulationVehicle` (batched `State` read + rotor-wrench / joint apply
over the tensor API) and `lab.LabVectorizedEnv`, the kernel composed into a
`DirectRLEnv` that trains GPU-parallel. Verified end-to-end: kernel unit tests
incl. the **Isaac-free import boundary**; a live-sim vehicle boot-smoke (hover
holds altitude, zero-thrust falls, NED frames correct); and a 16-env runner
construct+step on `cuda:0` (finite obs/reward, hover beats random).

**Not a moat — deliberately:** the plant owns only control _allocation_
(geometry → wrench); the rotor _command → thrust_ motor model is pluggable —
adopt Isaac Lab's contrib `Multirotor`/ `Thruster` for motor lag rather than
rebuilding it. Next: rebase IDR's racer + fsc's SITL/manipulation onto these
contracts. `isaacrace` remains the minimal reference task.
