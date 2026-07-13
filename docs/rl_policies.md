# RL Control Policies: Training and Evaluation

Instead of hand-tuning a controller, you can **train a policy** to fly — over thousands of
vehicles in parallel on the GPU. isaacflight composes its kernel into an Isaac Lab
`DirectRLEnv` and trains it with rsl_rl PPO. This page covers the `Task` contract, the two
reference tasks, how to run training/evaluation, and the one reward-shaping lesson that decides
whether a quadrotor policy converges at all.

```mermaid
flowchart LR
    P["Policy (PPO)"] -->|actions [-1,1]| ENV["LabVectorizedEnv<br/>(DirectRLEnv, N envs)"]
    ENV -->|obs, reward, done| P
    subgraph ENV
      T["Task<br/>(obs · reward · done · reset)"]
      Q["Quadrotor + Vehicle"]
    end
```

!!! abstract "The two-runner split, RL side"
    The batched RL path uses the non-blocking `VectorizedRunner`, realized as
    [`LabVectorizedEnv`][isaacflight.lab.runner.LabVectorizedEnv]. There is **no `Backend`
    object** here — the trainer's policy *is* the backend, sitting outside the env. (The blocking
    SITL runner is a separate world; see [Integration with SITL](sitl_integration.md).)

## The Task contract — [`Task`][isaacflight.task.Task]

A task defines the RL problem — what the policy sees, what it's rewarded for, when the episode
ends — as batched, torch-only methods:

| method | returns | role |
|---|---|---|
| `observation(state)` | `(num_envs, OBS_DIM)` | the policy's input |
| `reward(state)` | `(num_envs,)` | per-step reward |
| `done(state)` | `(num_envs,)` bool | termination |
| `reset(env_ids)` | — | reset per-env task state |
| `pre_step(state)` | — | hook: latch pre-physics state (e.g. for a progress reward) |
| `post_step(state)` | — | hook: compute the shared transition **once**, post-physics |
| `metrics()` | `dict[str, (num_envs,)]` | diagnostics surfaced in the env `extras` |
| `initial_state(env_ids)` | `dict \| None` | task-owned spawn distribution |

!!! note "Why the `pre_step` / `post_step` hooks exist"
    The env calls `done` **before** `reward`, so neither may be the one that computes a shared
    per-step transition (like "how far did we move toward the gate?"). `pre_step` latches the
    pre-physics state and `post_step` computes the transition **once** after physics — so
    `done`, `reward`, and `observation` become pure reads and can't disagree about the step.

## The two reference tasks

=== "`HoverTask` (now downstream: getting-started/rl/tasks/hover.py)"

    Hold a target position. **Observation (13):** `[target − position (3), linear_velocity (3),
    attitude xyzw (4), angular_velocity (3)]`. **Reward:**

    ```python
    proximity = 1 - tanh(dist / pos_scale)                       # (0, 1], sharp near the goal
    reward = alive + pos_weight*proximity - vel_weight*speed - spin_weight*spin
    #        alive=0.5, pos_weight=2.0, pos_scale=0.8, vel_weight=0.1, spin_weight=0.05
    ```

    **Termination:** too far (`‖target − pos‖ > 8 m`) or grounded (`z < 0.1 m`).

=== "[`RaceTask`][isaacflight.examples.race_task.RaceTask]"

    Fly an ordered gate loop (a torch port of IDR's race course). **Observation (16), all in the
    *target-gate frame*** so it's gate-invariant: relative position/velocity, roll/pitch/gate-
    relative-yaw, body rates, and the next gate's relative pose. **Reward** is closing-distance
    progress + a gate bonus, with a crash override:

    ```python
    progress = ‖pos_old − gate‖ − ‖pos_new − gate‖              # latched pre_step, scored post_step
    base     = progress + gate_bonus*passed - RATE_PENALTY*spin  # gate_bonus=10.0
    reward   = CRASH_REWARD if crashed else base                 # CRASH_REWARD=-10.0
    ```

    **Termination:** ground, out-of-bounds, or (optionally) an off-window gate-plane crossing.
    The loop never "finishes"; it spawns behind a random gate to exercise the whole course.

### The reward-shaping lesson (read this before you tune anything)

The naive hover reward — raw `−distance`, terminate on crash — **never converges**, and the
reason is subtle and worth understanding, because it recurs across every regulation task:

!!! danger "All-negative reward + crash-termination makes *dying optimal*"
    With an all-negative reward, ending the episode **stops the bleeding**. And a *terminated*
    step does not bootstrap a future value (there is no next state to carry value forward). So
    the highest-return behaviour PPO can find is to **end the episode as fast as possible** — it
    learned to **crash on spawn**. Mean episode length collapsed **227 → ~52 steps**; the
    "reward" curve rose only because episodes got shorter. This is a *sign-of-survival* failure,
    not a task-difficulty one — it's exactly why racing (a positive *progress* reward) trains and
    naive hover doesn't.

The fix is the standard Isaac Lab quadcopter recipe, and it's what `HoverTask.reward` implements:

- a **bounded positive proximity bonus** (steep near the target via `tanh`), so sustained hover
  is the high-return strategy;
- a **per-step alive bonus**, so a crash *forfeits* all that future reward;
- **`gamma = 0.999`** — a regulation task must value the full episode, not just the next step.

`RaceTask` applies the same principle from the other side: it penalizes *death* (`CRASH_REWARD`),
not *living*, which dodges the suicide mode by construction.

## The environment — [`LabVectorizedEnv`][isaacflight.lab.runner.LabVectorizedEnv]

The kernel composed into a `DirectRLEnv`. On construction it loads a data-driven airframe
(USD + geometry + motor), reads mass live from the USD, builds a
[`Quadrotor`][isaacflight.quadrotor.Quadrotor], wraps the Articulation in
[`ArticulationVehicle`][isaacflight.lab.vehicle.ArticulationVehicle], and selects the task.

The step pipeline maps env callbacks to task hooks: `_pre_physics_step` clamps actions to
`[-1, 1]` and calls `task.pre_step`; `_apply_action` computes per-rotor thrust force-at-links (+
the yaw couple); `_get_dones` calls `task.post_step`, pushes `task.metrics()` into `extras`, and
returns `(died, truncated)`; `_reset_idx` uses `task.initial_state` (task-owned spawn) or the
env's noise-box spawn.

!!! tip "Task-pluggability — same pipeline, different problem"
    `cfg.task` selects the task without touching the step loop: `"race"` → `RaceTask`,
    `"payload_track"` → `PayloadTrackTask`. Key config knobs (dotted overrides):
    `env.num_envs`, `env.episode_length_s` (default 8 s @ 100 Hz), `env.airframe`,
    `env.spawn_noise`, `env.collide_crash`, `env.effectiveness` (IDR classical plant).

## Running training and evaluation

Config style: launcher flags (`--headless`, `--device`) are argparse; **everything else is a
dotted `key=value` OmegaConf override** merged over `RunCfg` (a typo'd key raises). Always prefix
`env -u PYTHONPATH`, and note the verdict is mirrored to `/tmp/isaacflight_*.txt` (pollable —
Isaac can hang on shutdown).

```bash
# TRAIN — rsl_rl PPO; checkpoints land in train_out/<run_name>/model_<iter>.pt
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    isaacflight-train env.num_envs=4096 run_name=race_v3 --headless

# PLAY — load the latest checkpoint, deterministic rollout, report mean dist / z-error
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    python -u -m isaacflight.examples.race_eval run_name=hover_shaped --headless

# EVAL SURVIVAL — IDR eval_compare protocol: mean gates, survival %, mean episode length
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    python -u -m isaacflight.examples.race_eval task=race run_name=race_run \
    play.num_envs=256 --headless
```

Common knobs: `task=race|payload_track`, `run_name=...`, `env.num_envs=4096`,
`agent.max_iterations=200`, **`agent.gamma=0.999`**, `agent.learning_rate=3e-4`,
`agent.resume=<model_N.pt>` (continue a run: model + optimizer + obs-norm restore,
iteration numbering carries on), `play.num_envs`, `play.checkpoint=<path>`
(default: latest). The PPO architecture (MLP `[128,128]`
elu, GAE `lam=0.95`, adaptive-lr `desired_kl=0.01`) is fixed in the shared builders, so the
policy can't drift between train and rollout.

## The train → play → eval flow

```python
# TRAIN (isaacflight.apps.train)
env    = RslRlVecEnvWrapper(LabVectorizedEnv(env_cfg))   # DirectRLEnv → rsl_rl VecEnv
runner = OnPolicyRunner(env, agent_cfg, log_dir=log_dir, device=dev)
runner.learn(num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True)
# → saves train_out/<run_name>/model_<last>.pt

# EVAL (examples/race_eval.py) — same builders, no writer
runner.load(latest_ckpt, load_optimizer=False)
policy = runner.get_inference_policy(device=dev)
obs = env.get_observations()
for _ in range(cfg.play.steps):
    with torch.inference_mode():
        actions = policy(obs)
    obs, rew, dones, extras = env.step(actions)   # race: extras["gates_passed"]
# verdict → /tmp/isaacflight_race_eval.txt
```

## Where to go next

- **[Vehicle Abstraction](vehicle_abstraction.md)** — the vehicle/actuation the env drives.
- **[Traditional Estimation & Control](trad_ec.md)** — the classical baseline a policy is measured against.
- **[Integration with SITL](sitl_integration.md)** — the other execution model, for autopilot-in-the-loop.
