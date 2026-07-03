# isaacflight — getting started (a downstream consumer)

A minimal, **out-of-tree** project that consumes [`isaacflight`](../../) the way a real
client would: `uv add` it, define/import a `Task`, and train a hover policy with rsl_rl —
using **only isaacflight's public API**. Nothing here imports isaacflight's private
`examples._builders` / `examples._config`; the full agent stack is spelled out in
`train_hover.py`, which is the whole point (it proves the public API is self-sufficient
and teaches the consumption pattern).

```
getting-started/rl/
├── pyproject.toml     # consumer project: isaacflight path dep + the isaaclab group + nvidia index
├── .python-version    # 3.11 (Isaac Sim 5.1 / Isaac Lab 2.3.x is cp311)
├── train_hover.py     # boot Isaac -> build LabVectorizedEnv(HoverTask) -> PPO train -> save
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

## 2. Define (or import) a Task

A `Task` is isaacflight's obs / reward / termination / reset contract. This demo imports
the reference one straight from the top-level package:

```python
from isaacflight import HoverTask   # hold a target ENU position
```

To fly your own problem, subclass the public `Task` ABC (`from isaacflight import Task`)
and implement `observation` / `reward` / `done` / `reset` (see `isaacflight.tasks` for the
`HoverTask` reference). The env hosts `HoverTask` by default — no wiring needed here.

## 3. Train

`LabVectorizedEnvCfg` already hosts `HoverTask` out of the box; `train_hover.py` only
scales the batch, picks the device, and hand-writes the PPO agent config.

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

- `from isaacflight import HoverTask, Task` — top-level exports (`isaacflight.__all__`).
- `from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg` — the
  concrete Isaac Lab vectorized runner (imports `isaaclab`, so it must be imported
  **after** the `AppLauncher` boot).

Everything else (`RslRlOnPolicyRunnerCfg`, `RslRlVecEnvWrapper`, `OnPolicyRunner`) comes
from Isaac Lab / rsl_rl directly — isaacflight deliberately does not re-export them.
