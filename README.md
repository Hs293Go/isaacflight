# isaacflight

**GPU-parallel drone simulation on NVIDIA Isaac Lab — classical control,
reinforcement learning, and real-autopilot SITL, all flying the same vehicle.**

![many drones racing a gate course at once in the live RTX viewport](docs/media/race_grid_rtx.gif)

_A grid of racers flying the gate course simultaneously in the live RTX viewport
— one trained policy, every drone. The framework runs this 4096-wide on one
GPU._

Isaac Lab batches physics to thousands of environments on a single GPU;
isaacflight turns that into a flight lab. One batch-native
`Vehicle / Sensor / Backend / Task` contract serves **three control paradigms**:

- **Tune classical controllers in parallel** — sweep 4096 (ESKF, PD) gain
  vectors at once and keep the best.
- **Train RL policies in minutes** — 4096-env PPO on one RTX 3080.
- **Fly a real autopilot in the loop** — PX4 over MAVLink lockstep, against the
  same vehicle and sensors.

## Quick start

```bash
UV_HTTP_TIMEOUT=1000 uv sync            # torch-only kernel: contracts, controllers, ESKF -- no sim needed
uv run pytest -q   # ~130 tests, ~2 s

UV_HTTP_TIMEOUT=1000 uv sync --group isaaclab   # the full sim (Isaac Sim 5.1 / Isaac Lab 2.3; RTX GPU)
OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    python -m isaacflight.examples.classical_nav --headless
```

> [!WARNING]
>
> If `uv sync` fails due to a network timeout, set `UV_HTTP_TIMEOUT=1000` (or
> higher) in your shell and retry (or prepend it to the command), e.g.
>
> ```bash
> UV_HTTP_TIMEOUT=1000 uv sync
> ```

> [!TIP] A sourced ROS distro leaks its `PYTHONPATH` into the venv and breaks
> imports. If you have one, prefix commands with `env -u PYTHONPATH`.

Then pick a lane: [`getting-started/rl/`](getting-started/rl/) trains a hover
policy, then a perception-aware tracker;
[`getting-started/sitl/`](getting-started/sitl/) flies PX4 against the Isaac
drone. Both are standalone downstream projects that consume isaacflight through
its public API — copy one as your starting point.

## 1 · Tune classical controllers in parallel

> Think
> [SimuLink parsim](https://www.mathworks.com/help/simulink/slref/parsim.html),
> but for GPU-parallel Isaac physics.

![16 drones flying a closed 3D saddle circuit, coloured by tracking RMS](docs/media/saddle.gif)

`classical_sweep` flies **4096 gain vectors at once** — every drone tracks the
same min-snap **saddle circuit** (a closed 3D lap of two Split-S half-loops,
above) on the GPU articulation plant, each with a different (ESKF, PD) tuning,
scored by position-error RMS against the reference. Because the estimator _and_
the controller are torch-native and batch-aware, the whole parameter space fits
on one GPU and the answer comes back in minutes: a stiff `kp` with a
responsive-`R` estimate **hugs the circuit to ~9 cm RMS**, and the winning gains
transfer straight into the single-drone `classical_nav` demo. See
`src/isaacflight/examples/classical_{sweep,nav}.py`.

### Running this example

Viewing the drone navigating a 3D circuit in the RTX viewport:

```bash
uv run --group isaaclab python -m isaacflight.examples.classical_nav
```

Running the parameter sweep

```bash
uv run --group isaaclab python -m isaacflight.examples.classical_sweep
```

Stressing the same controller with the aero options — a wind field, a cable-slung
load (section 3), or both. The saddle breaks the swept tuning near 0.3 kg via swing
resonance, so probe upward from light loads:

```bash
# 6 m/s steady wind + 1.5 m/s gusts (OQCRL rotor drag on the air-relative velocity)
uv run --group isaaclab python -m isaacflight.examples.classical_nav --wind 6 --gust 1.5

# hang a 0.2 kg load on the 1 m cable (the circuit lifts itself to clear the load)
uv run --group isaaclab python -m isaacflight.examples.classical_nav --payload_mass 0.2

# both: the 0.3 kg recipe load in a 3 m/s breeze -- watch it break
uv run --group isaaclab python -m isaacflight.examples.classical_nav --payload --wind 3 --gust 1
```

## 2 · Train RL policies in parallel

![a policy threading isaac-drone-racing's figure-8 gate course](docs/media/race.gif)

**Racing.** We replicate
[isaac-drone-racing](https://github.com/Hs293Go/isaac-drone-racing)'s Isaac port
of
[TU Delft's end-to-end RL racing controller](https://github.com/tudelft/optimal_quad_control_RL/tree/icra2025)
and remove its main limitation: base Isaac Sim is single-env, so its training is
slow. On Isaac Lab, isaacflight batches the course to **4096 environments** and
trains in minutes on one RTX 3080 — the policy flies **isaac-drone-racing's
8-gate figure-8 to 32 gates / 100 % survival**, four full laps from every spawn,
matching the native racer on its own evaluation protocol.

### Running this example

```bash
# Train a policy (4096 envs by default), then evaluate and watch that run:
uv run --group isaaclab isaacflight-train
uv run --group isaaclab python -m isaacflight.examples.race_eval play.num_envs=256 --headless
uv run --group isaaclab python -m isaacflight.examples.race_eval play.num_envs=16
```

`race_eval` rolls out the newest checkpoint from `isaacflight-train`'s run
(`run_name=race` by default) — with `--headless` it is the pure survival report;
without it the same rollout renders live in the RTX viewport, gate frames drawn in
(keep `play.num_envs` modest windowed).

### Defining a new training task (worked example)

![perception-aware tracking of a drifting target](docs/media/track_drift.gif)

**Perception-aware tracking.** The [PAMPC](https://github.com/uzh-rpg/rpg_mpc)
problem solved with RL: orbit a target while a body-fixed camera keeps it in the
field of view — **15 cm contouring error, 100 % FOV at 0.5 m/s drift**. It lives
in [`getting-started/rl/`](getting-started/rl/) as the worked example of adding
a task.

### Defining a new training task (code overview)

Defining a task is the whole job. Implement the Isaac-free `Task` contract —
batched `observation`, `reward`, `done`, `reset`, and the obs width `OBS_DIM`:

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
        # an all-negative reward + crash-termination makes DYING optimal, so PPO
        # learns to crash on spawn.
        dist = torch.linalg.norm(self._target - state.position, dim=-1)
        proximity = 1.0 - torch.tanh(dist / 0.8)   # (0, 1], steep near the goal
        return 0.5 + 2.0 * proximity               # alive bonus + proximity

    def done(self, state: State) -> torch.Tensor:             # crashed | diverged
        grounded = state.position[..., 2] < 0.1
        far = torch.linalg.norm(self._target - state.position, dim=-1) > 8.0
        return grounded | far

    def reset(self, env_ids=None) -> None:
        pass  # no per-episode task state; the env writes the spawn pose
```

Then inject it and train — the env is a normal Isaac Lab `DirectRLEnv`:

```python
from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg
from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

cfg = LabVectorizedEnvCfg()
cfg.scene.num_envs = 4096
cfg.task_factory = HoldTask   # or a factory: lambda n, d: HoldTask(n, d, ...)

env = LabVectorizedEnv(cfg)   # a DirectRLEnv, 4096 envs on the GPU
runner = OnPolicyRunner(RslRlVecEnvWrapper(env), agent_cfg.to_dict(), log_dir, device)
runner.learn(num_learning_iterations=300)
```

> [!NOTE] `Task` is part of the Isaac-free kernel: you can unit-test a new task
> without booting the sim.

## 3 · Transport a slung payload — classical vs RL, one rig

![a drone carrying a cable-slung payload around its reference ring in wind](docs/media/slung.gif)

_THE PAYLOAD — not the drone — tracks the orange ring while a 6 m/s wind + 1.5
m/s gusts work against it; the cable flips amber whenever the load strays past
10 cm. Rendered by `scripts/viz_slung.py` from a `--dump` rollout — the
classical and RL reporters share the dump schema, so both render with the same
script._

**Slung-load transport.** No bespoke "drone with payload" USD: `PayloadCfg`
composes a cable + payload onto the spawned craft as articulation links (passive
spherical joints, authored at spawn — PhysX integrates the pendulum), and
`WindCfg` blows a per-env steady + Ornstein–Uhlenbeck gust field back. The rig
is validated against closed-form mechanics (free-support pendulum period to 0.3
%, tether tension exact), and **both control paradigms fly the same rig and
report the same table**: the classical flat-output cascade (Sreenath et al.)
holds the payload to **3.7 cm RMS in calm air, 8.1 cm at 6 m/s + gusts**; the RL
`PayloadTrackTask` policy (wind unobserved) reaches **8.0 → 14.2 cm at 100 %
survival**. On this gentle rig the model-based cascade still wins — the table is
the scoreboard an RL policy must beat.

### Running this example

```bash
# The classical baseline: one batch sweeps the whole wind grid -> the metric table
uv run --group isaaclab python -m isaacflight.examples.slung_track --headless

# Watch it instead (live viewport, one env per wind climate)
uv run --group isaaclab python -m isaacflight.examples.slung_track --seeds 1

# Train the RL task on the same rig (wind DR), then score it on the SAME table
uv run --group isaaclab isaacflight-train \
    task=payload_track run_name=payload env.episode_length_s=12 \
    agent.max_iterations=1500 agent.obs_normalization=true \
    env.wind_speed_hi=6.0 env.wind_gust_hi=1.5
uv run --group isaaclab python -u -m isaacflight.examples.slung_eval run_name=payload
```

The eval recalls the task and obs-normalization from the run's `run_cfg.yaml`
(written by the trainer), so `run_name` is all it needs; explicit flags still
override, and pre-sidecar runs pass them as before.

Watch it live instead of headless: the SAME eval renders in the RTX viewport when
run without `--headless` (`--seeds 1` gives six rigs, one per wind climate, rings and
crimson loads drawn in; close the window to stop and the table prints over what
flew). The single-drone classical demo flies the same rig on the aggressive saddle —
`classical_nav --payload_mass 0.2 --wind 3` and friends (section 1) probe where the
swept tuning breaks.

Composing the rig is two config fields on the env — it works under any task
(`env.payload=true` hangs the load under a hover or race policy, for instance):

```python
from isaacflight import PayloadCfg, WindCfg
from isaacflight.lab.runner import LabVectorizedEnvCfg

cfg = LabVectorizedEnvCfg()
cfg.payload = PayloadCfg(cable_length=1.0, payload_mass=0.3)  # cable + load become
#   articulation links at spawn; State.payload_* carries the load's motion
cfg.wind = WindCfg(steady=(3.0, 0.0, 0.0), gust_std=1.5)  # drag on body + payload
```

### Visualizing a rollout

Both reporters record the shared geometry schema with `--dump`; the render is
Isaac-free (`numpy + matplotlib`, per
[docs/visualization.md](docs/visualization.md)):

```bash
uv run --group isaaclab python -m isaacflight.examples.slung_track --headless \
    --dump slung.npz     # or: slung_eval ... --dump slung.npz for the RL rollout
uv run python scripts/viz_slung.py slung.npz slung.gif
```

## 4 · Fly a real autopilot in the loop (SITL)

_(demo capture coming — a survey mission with QGroundControl alongside)_

PX4 flies the **same** `Vehicle` / `Sensor` contract as the RL and classical
stacks, over MAVLink HIL lockstep: isaacflight synthesizes the IMU / GPS / baro
/ mag stream, PX4's EKF2 converges on it, and the returned motor commands drive
the Isaac articulation. The blocking round-trip (and its hang risk) is
quarantined in a dedicated single-vehicle runner, so parallel RL never inherits
it — see [`getting-started/sitl/`](getting-started/sitl/) and
[docs/sitl_integration.md](docs/sitl_integration.md).

### Running this example

Needs the `sitl` group and a PX4 SITL build; PX4 then flies the Isaac drone over
MAVLink lockstep:

```bash
uv run --group isaaclab --group sitl \
    python -m isaacflight.examples.sitl_offboard --headless --mode rate
```

Alternatively, you can run an open SITL session using Isaac as the HIL backend,
and interact with it from your preferred ground control software or offboard
control script:

```bash
uv run --group isaaclab --group sitl isaacflight-sitl-launch --agent --px4_terminal
```

> [!TIP]
>
> The `--agent` flag also starts the Micro XRCE DDS agent, which exposes the PX4
> uORB topics to ROS2.
>
> The `--px4_terminal` flag opens a PX4 console in a new terminal window, which
> gives you shell access to the PX4 SITL instance.

## The API you'll actually touch

| you want to…                  | reach for                                                                                                            |
| ----------------------------- | -------------------------------------------------------------------------------------------------------------------- |
| define an RL problem          | `Task` — implement `observation` / `reward` / `done` / `reset` + `OBS_DIM`                                           |
| train it at 4096 envs         | `LabVectorizedEnvCfg.task_factory` → `LabVectorizedEnv` (a `DirectRLEnv`)                                            |
| fly classically               | `PDController.set_reference(...)` closing the loop on `Eskf.state()` — both batched                                  |
| pick / randomize a craft      | `load_airframe("sourceone_racer" \| "iris")` (vendored USDs), `MotorDRConfig`, `BodyDrag`                            |
| hang a slung load / blow wind | `PayloadCfg` / `WindCfg` on `LabVectorizedEnvCfg` — composed at spawn; `State.payload_*` + `tension()` read the load |
| read the state anywhere       | `State` — ENU-FLU tensors with NED-FRD accessors at the autopilot boundary                                           |
| fly a real autopilot          | `isaacflight.mavlink.Px4Backend` on the lockstep runner (`getting-started/sitl/`)                                    |

Everything is **batch-native** (leading `num_envs` dim) from line one, and the
kernel imports without booting Isaac — enforced by a test.

## Performance

**925,691 env-steps/s at 4096 envs** on an RTX 3080 (PhysX articulation racer +
task obs/reward + airframe motor model, headless). The kernel and full-env
benchmark harnesses ship in `scripts/bench_*.py`; measured tables, scaling
analysis, and honest comparison to the incumbents' published numbers are in
[docs/benchmarks.md](docs/benchmarks.md).

## Learn more

- [Design: the kernel and the two runners](docs/design.md) — why it's shaped
  this way; the contracts, the execution split, and the three lineages it
  distills.
- [docs/benchmarks.md](docs/benchmarks.md) — measured throughput + methodology.
- [docs/visualization.md](docs/visualization.md) — the figures above: the RTX
  grid is a live viewport capture; each metric animation is Isaac-free,
  dump-driven, and reproducible.
