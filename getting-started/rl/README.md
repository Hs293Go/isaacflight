# isaacflight — getting started (a downstream consumer)

A minimal, **out-of-tree** project that consumes [`isaacflight`](../../) the way a real
client would: `uv add` it, **define your own `Task`**, and train a policy for it with
rsl_rl — using **only isaacflight's public API**. Nothing here imports isaacflight's
private `examples._builders` / `examples._config`; the task, the injection, and the full
agent stack are spelled out in this folder — the whole point being that you can host a
task the kernel has never heard of.

```
getting-started/rl/
├── pyproject.toml     # consumer project: isaacflight path dep + the isaaclab group + nvidia index
├── .python-version    # 3.11 (Isaac Sim 5.1 / Isaac Lab 2.3.x is cp311)
├── custom_task.py     # OUR Task (public Task ABC, OBS_DIM=10) -- the "your own problem" bit
├── train_hover.py     # boot Isaac -> inject SimpleHoverTask via task_factory -> PPO -> save
├── play_hover.py      # load the checkpoint -> roll out -> report mean held-hover distance
└── README.md          # this file
```

## 1. Add isaacflight as a dependency

isaacflight is **unpublished**, so this project depends on it as a local **editable path**
source. It is already wired in `pyproject.toml`:

```toml
dependencies = ["isaacflight"]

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
# from getting-started/ ; env -u PYTHONPATH keeps a sourced ROS PYTHONPATH from leaking in
env -u PYTHONPATH uv sync --group isaaclab
```

## 2. Define your OWN Task — and inject it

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

## 3. Train

`train_hover.py` injects `SimpleHoverTask` (step 2), scales the batch, picks the device,
and hand-writes the PPO agent config.

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    python -u train_hover.py --headless --iterations 50 --num_envs 4096
```

- `-u` (unbuffered) so the per-iteration logs stream instead of looking like a hang.
- Checkpoints land in `train_out/hover/model_<iter>.pt`.
- Drop `--headless` to watch it in the Isaac Sim viewport.

## 4. Play (roll out the checkpoint)

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    python -u play_hover.py --headless
```

Reports the mean distance to the hover target over the rollout and a `held(<0.5m)`
verdict (mean over all envs and all steps — not a cherry-picked best rollout).

## The public surface this demo relies on

- `from isaacflight import Task, State` — the task contract + the batched state it reads
  (top-level exports, `isaacflight.__all__`).
- `LabVectorizedEnvCfg.task_factory` — the injection hook: a `(num_envs, device) -> Task`
  callable (typed `isaacflight.task.TaskFactory`). The runner hosts whatever it builds and
  sizes its obs space from the task's `OBS_DIM` — it never names your task.
- `from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg` — the
  concrete Isaac Lab vectorized runner (imports `isaaclab`, so import it **after** the
  `AppLauncher` boot).

Everything else (`RslRlOnPolicyRunnerCfg`, `RslRlVecEnvWrapper`, `OnPolicyRunner`) comes
from Isaac Lab / rsl_rl directly — isaacflight deliberately does not re-export them.
