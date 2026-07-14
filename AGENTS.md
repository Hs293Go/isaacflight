# Codex working instructions

Read `CLAUDE.md` before editing this repository. Its architecture, environment,
testing, style, and commit rules apply to Codex work as well.

## Slung-load research prototype

Before changing the analytical variable-length slung-load work, read:

- `getting-started/rl/simplified_slung/PROGRESS.md`
- `getting-started/rl/simplified_slung/README.md`
- `/home/longhao/source/JGCD-paper-longhao/support_document.tex` when the
  derivation or notation needs to be checked against the paper

Keep this analytical research plant confined to
`getting-started/rl/simplified_slung/`. Do not move it into the isaacflight
kernel or its Isaac/PhysX examples. The production framework remains
Isaac-Lab-first; this directory is a staged research experiment used before a
later PhysX implementation.

Run Python and tests with `PYTHONPATH` removed because the sourced ROS
environment is incompatible with this repository's Python environment. The
working command in this checkout is generally:

```bash
env -u PYTHONPATH .venv/bin/python ...
```

For commands launched from the slung-load directory, use
`../../../.venv/bin/python` instead.

After a material modelling change, training run, or evaluation, update
`getting-started/rl/simplified_slung/PROGRESS.md` with the decision, checkpoint,
metrics, plot path, and an honest caveat if the result is zero-shot or otherwise
not directly comparable. Do not commit unless the user asks.

## Reproducing the X650 slung-load result on another computer

The complete commands for all four PPO systems and the Google Drive artifact
manifest are in `docs/slung-load/ppo-training-and-simulation.md`.

A plain `git push` does not currently transfer the complete runnable result:

- repository changes must be committed before they can be pushed;
- the X650 USD remains in the separate `fsc_PegasusSimulator` checkout and is
  neither copied into nor modified by this repository;
- `train_out/` is gitignored, so PPO checkpoints and plots need a separate
  artifact transfer such as Git LFS, a release artifact, or `scp`.

The only current valid upright checkpoint is:

```text
train_out/x650_variable_slung_circle_v4_upright_continue/model_598.pt
```

Do not use checkpoints through v3. They were trained before the hook-frame reset
was corrected; v3 flew with an upside-down vehicle and compensating local `-Z`
thrust. The v4 model uses the authored upright Pegasus orientation, rotor-local
`+Z` thrust, and moving propeller joints.

On a new Linux machine with an NVIDIA RTX GPU, a compatible NVIDIA driver,
Python 3.11, `git`, and `uv`, clone the repository and install the pinned Isaac
Sim 5.1 / Isaac Lab 2.3 environment:

```bash
env -u PYTHONPATH UV_HTTP_TIMEOUT=1000 uv sync --group isaaclab
env -u PYTHONPATH .venv/bin/pytest -q
```

Clone or copy `fsc_PegasusSimulator`, then set the USD location explicitly so
the new machine does not depend on Longhao's absolute home path:

```bash
export ISAACFLIGHT_X650_USD=/absolute/path/to/x650.usd
```

Restore `model_598.pt` at the path above and validate the plant first:

```bash
env -u PYTHONPATH \
  OMNI_KIT_ACCEPT_EULA=YES \
  ISAACFLIGHT_X650_USD="$ISAACFLIGHT_X650_USD" \
  .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/smoke.py \
  --headless --device cuda:0 --num_envs 1 --steps 100 --hover
```

Launch the visible trained rollout without `--headless`:

```bash
env -u PYTHONPATH \
  OMNI_KIT_ACCEPT_EULA=YES \
  ISAACFLIGHT_X650_USD="$ISAACFLIGHT_X650_USD" \
  .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/evaluate.py \
  train_out/x650_variable_slung_circle_v4_upright_continue/model_598.pt \
  --device cuda:0 --num_envs 1 --steps 10000 --trajectory circle
```

The reference evaluation for this checkpoint used 64 environments for 1,500
steps: 100% survival, payload RMS `0.077 m`, maximum `||r|| = 0.103`, cable
range `[0.750, 1.250] m`, and zero ground, divergence, or angle failures.
