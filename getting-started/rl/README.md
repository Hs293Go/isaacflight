# isaacflight — getting started (a downstream consumer)

A minimal, **out-of-tree** project that consumes [`isaacflight`](../../) the way a real
client would: `uv add` it, **define your own `Task`**, and train a policy for it with
rsl_rl — using **only isaacflight's public API**. Nothing here imports isaacflight's
private `examples._builders` / `examples._config`; the task, the injection, and the full
agent stack are spelled out in this folder — the whole point being that you can host a
task the kernel has never heard of.

Two tiers, same public API, increasing difficulty:

- **Tier 1 — hover**: the hello-world. Define a `SimpleHoverTask`, inject it, train, play.
- **Tier 2 — perception-aware target tracking**: a genuinely harder, *coupled* problem —
  orbit a target while keeping a body-fixed camera locked on it — that takes on (and
  out-measures) a perception-aware **MPC**, and generalizes to a *drifting* target.

```
getting-started/rl/
├── pyproject.toml     # consumer project: isaacflight path dep + the isaaclab group + nvidia index
├── .python-version    # 3.11 (Isaac Sim 5.1 / Isaac Lab 2.3.x is cp311)
│                      # --- Tier 1: hover ---
├── custom_task.py     # OUR Task (public Task ABC, OBS_DIM=10) -- the "your own problem" bit
├── train_by_hand.py   # the ONE hand-rolled rsl_rl trainer (fork it when you need to)
├── play_hover.py      # load the checkpoint -> roll out -> report mean held-hover distance
├── tasks/hover.py     # the reference hover, discovered BY NAME: isaacflight-train task=hover
│                      # --- Tier 2: target tracking ---
├── track_task.py      # PerceptionTrackTask: orbit + keep the target in the camera FOV
├── play_track.py      # roll out -> contour/lag/FOV metrics (+ --dump for the GIF)
├── viz_track.py       # dumped .npz -> annotated GIF (Isaac-free matplotlib)
└── media/             # track.gif (static; the drifting GIF ships in docs/media/)
```

## Setup — add isaacflight as a dependency

isaacflight is **unpublished**, so this project depends on it as a local **editable path**
source. It is already wired in `pyproject.toml`:

```toml
dependencies = ["isaacflight", "matplotlib>=3.8"]

[tool.uv.sources]
isaacflight = { path = "../..", editable = true }
```

To consume a tagged release from git instead, swap the source (no other change):

```bash
uv add "isaacflight @ git+https://github.com/<you>/isaacflight@v0.1.0"
```

The heavy Isaac Sim / Isaac Lab stack is an **opt-in group** (mirroring isaacflight's own
`isaaclab` group + the NVIDIA index). Sync it once:

```bash
# from getting-started/rl/ ; env -u PYTHONPATH keeps a sourced ROS PYTHONPATH from leaking in
env -u PYTHONPATH uv sync --group isaaclab
```

---

# Tier 1 — hover

## Define your OWN Task — and inject it

A `Task` is isaacflight's obs / reward / termination / reset contract. This project
defines **its own** in [`custom_task.py`](custom_task.py) — `SimpleHoverTask`, written
against the public `Task` ABC with no isaacflight internals:

```python
from isaacflight import State, Task

class SimpleHoverTask(Task):
    OBS_DIM = 10                                  # the env sizes obs from THIS

    def observation(self, state: State): ...      # -> (num_envs, 10)
    def reward(self, state: State): ...           # positive-dominant (see the file)
    def done(self, state: State): ...
    def reset(self, env_ids=None): ...
```

You host it by handing the runner a **factory**, `(num_envs, device) -> Task`. The kernel
runner never imports or names your task — it builds whatever you inject, and reads
`OBS_DIM` to size the observation space (no hand-synced obs width):

```python
env_cfg.task_factory = lambda n, d: SimpleHoverTask(n, d)
```

## Train + play

```bash
# The packaged trainer, hosting YOUR task by import path (checkpoints -> train_out/hover/):
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    isaacflight-train task=custom_task:SimpleHoverTask run_name=hover agent.max_iterations=50
# ... or the relocated reference hover, discovered by NAME from tasks/:
#   isaacflight-train task=hover run_name=hover
# ... or the hand-rolled wiring (same checkpoints dir):
#   python -u train_by_hand.py --headless --iterations 50 --num_envs 4096
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    python -u play_hover.py --headless
```

The packaged trainer hosts the injected task; `train_by_hand.py` spells the same PPO
wiring out by hand (fork it when you outgrow the packaged path). `play_hover.py`
reports the mean distance to the hover target over the rollout with a `held(<0.5m)` verdict
(all envs, all steps — not a cherry-picked best). The **positive-dominant reward** lesson
lives in `custom_task.py` and carries straight into Tier 2.

---

# Tier 2 — perception-aware target tracking (vs. a perception-aware MPC)

The same public API, a genuinely harder problem. We reproduce
**[PAMPC](https://github.com/uzh-rpg/rpg_mpc)** (Falanga et al., IROS 2018) — the seminal
perception-aware **MPC**: fly an action objective while a body-fixed camera keeps a landmark
in view — with **one isaacflight `Task` + PPO** (no online optimization), then extend past
the static-landmark case to a **constant-velocity drifting** one.

![tracking a drifting target](../../docs/media/track_drift.gif)

*Beyond the static case: the policy chases a target drifting at 0.5 m/s (crimson trail)
while the body-forward camera (green wedge) stays locked on it, and the orbit re-centres on
the moving target each step. Right panel — the camera→target angle never leaves the 30° FOV
cone. **Contour 0.18 m, altitude 6 cm, lag 0.32 m, FOV keep 100%** at 0.5 m/s drift — the
moving-target case the static-landmark demos don't cover. (The static
sub-10 cm precision result is [below](#results--static-target-sub-10-cm-precision).)*

## The problem

A quadrotor orbits a **static target** on a 2 m circle at 1.5 m altitude while a
**body-fixed forward camera** stays pointed at it. It's a *coupled* problem: position
tracking pulls the drone around the circle, while perception demands it continuously
**yaw to keep the target in view** — so the craft flies sideways, nose to the center.

PAMPC solves this as an **MPC** that balances an *action* cost (track the trajectory, spend
little control) against a *perception* cost — the landmark's projection error in the image
plane, i.e. keep it centred — re-optimizing a nonlinear program every control step.

We solve the static case to **sub-10 cm** (below), then extend the target to one that
**drifts at a constant velocity**: the orbit centre translates, so the drone must chase
*and* orbit *and* keep the camera locked — the realistic follow-cam problem the MPC would
have to re-solve each step with the target's predicted trajectory.

## The RL formulation — one `Task`

[`track_task.py`](track_task.py) defines `PerceptionTrackTask` in **public-API-only**
consumer code (`from isaacflight import State, Task, so3`), hosted by `LabVectorizedEnv`
through `cfg.task_factory` — the kernel never names it.

- **Reference** — a point orbiting the target with a 6 s period; each env carries its own
  phase, so a 4096-env batch covers the whole circle. Spawns land *on* the orbit, already
  moving tangentially and yawed at the center (training starts on-distribution).
- **Perception is geometric, not rendered** — the camera is the body **+x** axis; the
  target is "seen" when the angle to it is under the 30° FOV half-angle. That angle is
  both a reward term and a logged metric, so the policy is trained on and scored by the
  same visibility notion the MPC optimizes.
- **Reward — MPCC-decomposed** (positive-dominant, per the Tier-1 [hover lesson](custom_task.py)).
  Instead of one Euclidean `|ref−pos|`, the tracking error splits into two orthogonal parts
  (Model Predictive Contouring Control): **contouring** `e_c = hypot(‖p_xy‖−R, p_z−h)` (off
  the ring — a static hover-distance) and **lag** `e_l = R·wrap(phase−atan2 y,x)` (along the
  path — speed-limited). Contouring **dominates** (a linear far-pull + an *exponential*
  precision term), lag gets a softer `tanh`, plus perception (`tanh` on bearing). Decomposing
  by difficulty — see the [reward-shaping arc](#results--static-target-sub-10-cm-precision) —
  is what buys sub-10 cm.
- **Obs** (22) — reference error, velocity, **and centripetal-acceleration feedforward** (the
  accel the drone must match to stay on the ring — it nulls the systematic lag), own velocity
  / attitude / body rates, and the **target direction in the body frame** (the perception
  signal the policy yaws on).

## Train

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    isaacflight-train task=track_task:PerceptionTrackTask run_name=track \
    agent.obs_normalization=true agent.max_iterations=300
```

The packaged trainer hosts `PerceptionTrackTask` by import path (obs normalization on —
the obs mixes world-frame errors with body-frame signals; `gamma=0.999` for a
full-episode regulation task). Precision tracking
benefits from ~2× the iterations: pass `agent.resume=<ckpt>` to continue a run, chaining
two 300-iter runs into ~600 (`model_598.pt` was the best static checkpoint). The target's
drift-speed **curriculum** ramps 0 → 0.5 m/s over the run; warm-start from the static
policy (`--resume model_598.pt`) so the drift = 0 stage begins already expert.

## Play — score the policy

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    python -u play_track.py --headless
```

Rolls out the deterministic policy over a fresh batch and reports, over the **whole**
rollout (spawn transient included — not a cherry-picked lap):

- **contour / lag / combined RMS** — the MPCC split plus the raw Euclidean number [m]
- **FOV keep** — fraction of the flight the target is inside the 60° camera cone [%]
- **mean bearing** — mean camera-to-target angle [deg]

## Visualize (the GIF above)

```bash
# record 6 envs' geometry to an .npz, then render it (matplotlib, NO Isaac)
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    python -u play_track.py --headless --dump roll.npz
env -u PYTHONPATH uv run python viz_track.py roll.npz media/track.gif
```

`viz_track.py` is Isaac-free — it reads only the dumped `.npz`, so the animation can be
re-styled in seconds without re-booting the sim. It follows the shared visualization
grammar in [`docs/visualization.md`](../../docs/visualization.md).

## Results — static target (sub-10 cm precision)

Best policy on the **static** target (drift = 0; ~600 PPO iterations, two chained 300-iter
runs, 4096 envs, ~8 min on one GPU), scored over a full 256-env / 600-step rollout:

| metric | value | meaning |
|---|---|---|
| **contouring RMS** | **0.10 m** | off the 2 m ring — radius **8 cm** + altitude **6 cm**, both sub-10 cm |
| **lag RMS** | **0.16 m** | along-path arc behind the clock reference |
| **combined RMS** | **0.19 m** | raw `\|ref−pos\|` (contouring ⊕ lag) |
| **FOV keep** | **100 %** | target inside the 60° camera cone, whole flight |
| **mean bearing** | **13°** | camera→target angle (well inside the 30° budget) |

![static sub-10 cm orbit](media/track.gif)

The ring is held to **sub-10 cm on both axes** — a PAMPC-class result reached with **no
online optimization**: a fixed policy forward pass, not an NLP re-solved every step.

**The reward-shaping arc — the real lesson.** Orbit precision fell from 0.76 m to 0.10 m
across a sequence of reward *diagnoses* (positive-dominant throughout, per the Tier-1
[hover lesson](custom_task.py)):

| reward | orbit error | what it taught |
|---|---|---|
| `tanh(err/0.7)` on `\|ref−pos\|` | 1.42 m | a bounded `tanh` **saturates** past ~1 m — no pull to close a moving-reference lag |
| linear `1 − err/3` on `\|ref−pos\|` | 0.76 m | a **non-saturating** ramp keeps constant pull — but conflates two different errors |
| MPCC split, contouring under-weighted | contour 0.75 m | decomposing isn't enough — the ring term must **dominate** |
| MPCC, contouring-dominant + **Gaussian** peak | contour 0.31 m | a Gaussian peak has a **dead zone**; the drone stalls just outside it, orbiting wide |
| MPCC + **exponential** peak + accel FF + 2× iters | **contour 0.10 m** | exponential = gradient all the way to 0; feedforward nulls the lag → **sub-10 cm** |

Three ideas did the work: **(1)** MPCC's contouring/lag split, so a cheap static error
(the ring) isn't masked by an expensive dynamic one (the clock lag); **(2)** an
**exponential** precision term (no dead zone) instead of a Gaussian the drone stalls
outside of; **(3)** a **centripetal-acceleration feedforward** in the obs — the accel the
drone must match to hold the ring. Altitude, a pure hover-distance, hit sub-10 cm first;
radius, which needs sustained centripetal tilt *while* yawing, was the last to fall.

**Does MPCC's decomposition make tuning easier?** *Net easier* — you shape each error to
its own difficulty and get an honest, decomposable metric — but only once you also fix the
precision term's reachability. The split is necessary, not sufficient.

## Beyond the static case — a drifting target

The same `Task` generalizes to a **constant-velocity drifting target** (drift = 0 recovers
the static case above): the orbit re-centres on the moving target each step, and a
curriculum ramps the drift 0 → 0.5 m/s. The obs layout is unchanged (the drift rides in the
reference feedforward), so the policy **warm-starts from the sub-10 cm static checkpoint** —
it begins as an orbit expert and the curriculum feeds it ever-faster targets.

Best checkpoint at **0.5 m/s** drift (the target travels 3 m across the rollout):

| metric | value |
|---|---|
| **FOV keep** | **100 %** — the camera never loses the target while chasing |
| **altitude RMS** | **6 cm** — still sub-10 cm under drift |
| contouring RMS | 0.18 m (radius ~0.19 m holding the moving ring) |
| lag RMS | 0.32 m |

Precision loosens from the static 10 cm — chasing a moving centre is genuinely harder —
but **perception stays perfect** and altitude stays sub-10 cm. The static-landmark demos
don't cover a moving target; the same RL policy handles both.

Two findings shaped the tuning. **(1)** Training is **non-monotonic**, and more sharply the
policy *degrades when trained at the full 0.5 m/s* — a checkpoint sweep picks the
mid-curriculum `model_750` (trained only to ~0.36 m/s) as best *at* 0.5 m/s: it generalizes
up more stably than a policy trained at the edge of its capability. **(2)** A gentler
curriculum (longer ramp) plus a heavier lag weight tightened contouring from 0.25 → 0.18 m.

## What RL buys over the MPC here

- **No online solve.** The MPC re-optimizes a nonlinear program every control step; the
  policy is a 128×128 MLP — a fixed, microsecond forward pass, trivially real-time.
- **The coupling is learned, not linearized.** Position ↔ yaw ↔ FOV is baked into the
  value function instead of re-linearized each step around the current state.
- **It generalizes.** The same network handles every phase of the orbit and recovers the
  camera lock from off-nominal spawns — no per-scenario retuning of cost weights.

---

## The public surface these demos rely on

- `from isaacflight import Task, State, so3` — the task contract, the batched state it
  reads, and the rotation foundation (Tier 2's camera axis). Top-level exports,
  `isaacflight.__all__`.
- `LabVectorizedEnvCfg.task_factory` — the injection hook: a `(num_envs, device) -> Task`
  callable (typed `isaacflight.task.TaskFactory`). The runner hosts whatever it builds and
  sizes its obs space from the task's `OBS_DIM` — it never names your task.
- `from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg` — the
  concrete Isaac Lab vectorized runner (imports `isaaclab`, so import it **after** the
  `AppLauncher` boot).

Everything else (`RslRlOnPolicyRunnerCfg`, `RslRlVecEnvWrapper`, `OnPolicyRunner`) comes
from Isaac Lab / rsl_rl directly — isaacflight deliberately does not re-export them.
