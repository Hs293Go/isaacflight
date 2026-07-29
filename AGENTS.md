# Codex working instructions

Read `CLAUDE.md` before editing this repository. Its architecture, environment,
testing, style, and commit rules apply to Codex work as well.

## Core architecture and development guardrails

Preserve the one-way import layering `examples → lab → kernel`:

- `isaacflight/*.py` is the torch-only, batch-native kernel and must import
  without booting Isaac Sim or importing `isaaclab` at module load;
- `isaacflight/lab/` contains the concrete Isaac Lab integration and requires a
  booted app;
- `isaacflight/examples/` and `apps/` contain runnable demos and training entry
  points and must not become kernel dependencies.

Do not ship an analytical simulation plant in `src/`, `isaacflight/`, or the
examples. Ground-truth state must advance through the GPU-parallel Isaac-native
articulation plant. Analytical rigid-body dynamics are allowed under `tests/`
and in the staged research prototypes under `getting-started/rl/`; estimators,
controllers, and allocation code are not simulation plants. In particular,
do not add shipped code that advances true attitude by integrating angular rate,
computes gyroscopic rigid-body dynamics, or derives a body wrench from rotor
forces and moment arms. See `CLAUDE.md` for the exact discriminator and grep
signatures.

Keep these conventions intact:

- tensors carry a leading `num_envs` dimension;
- kernel quaternions use `(x, y, z, w)`, with Isaac's `(w, x, y, z)` converted
  only at the boundary;
- the active rotation maps body to world, `v_world = R · v_body`;
- Isaac/RL state is ENU-FLU and autopilot/SITL state is NED-FRD;
- `so3` is the branchless, batch-aware rotation foundation;
- `PDController` commands angular acceleration and converts it to torque using
  inertia and the gyroscopic term; do not replace it with craft-specific raw
  torque gains;
- keep `VectorizedRunner` non-blocking and batched, and isolate blocking MAVLink
  behavior to the single-environment `LockstepRunner`.

Always remove the sourced ROS `PYTHONPATH` when running Python. Use:

```bash
env -u PYTHONPATH uv run pytest -q
env -u PYTHONPATH uv sync --group isaaclab
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab python -m isaacflight.examples.classical_nav --headless
```

Run `ruff check <files>` for touched Python files; the repository uses the
system Ruff matching the pinned pre-commit revision. Public functions use
Google-style docstrings. Cite provenance for physical constants. Isaac may hang
during `sim_app.close()`, so headless smoke tests should be judged by their
flushed console/result-file verdict rather than clean process shutdown alone.
Commit only when the user asks; follow the commit trailers in `CLAUDE.md`.

## PX4 SITL direct-actuator offboard path

This repository has two distinct PX4 OFFBOARD paths. Do not conflate them:

- `src/isaacflight/examples/sitl_offboard.py` is the built-in MAVLink demo. It
  streams position or body-rate setpoints; it does not provide direct motor
  control.
- `isaacflight-sitl-launch --agent` runs the passive, real-time Isaac↔PX4 HIL
  plant and the Micro XRCE-DDS Agent. An external ROS 2 controller can publish
  PX4 `ActuatorMotors` in OFFBOARD mode; PX4 applies its arm/saturation gate and
  returns `HIL_ACTUATOR_CONTROLS` to Isaac.

The direct-actuator ROS 2 controller is intentionally external to this
repository. `scripts/direct_actuator_test.sh` is the end-to-end harness and
defaults to the external `apl20_ros/autopilot_node`, but its controller command,
setpoint command, ROS setup, and parameters are overridable. Its `IF_DIR`
currently points at `$HOME/python-scripts/isaacflight`, so adjust or override
that stale checkout path before running it from this checkout. See
`docs/sitl_integration.md` for the complete message flow and launch command.

### Validated FSC X650 staging path

The current staged X650 validation lives in two sibling workspaces, not here:

- plant and launchers: `/home/longhao/source/fsc_PegasusSimulator`;
- ROS autopilot: `/home/longhao/source/fsc_autopilot_ws/src/apl20`.

Use the stages in this order when changing motor order, signs, allocation, or
controller gains:

1. `scripts/start_x650_pinned_direct_actuator_test.sh` runs a translation-clamped,
   rotation-free X650 with an instantaneous calibrated rotor model. The temporary
   ROS pulse node is
   `/home/longhao/source/fsc_autopilot_ws/src/x650_direct_actuator_test_node.py`.
   Verify predicted rotor torque and measured angular-acceleration sign before
   attempting free flight.
2. `scripts/start_x650_ros_offboard_hover_test.sh` runs the free X650 with the
   measured `10.51 1/s` rotor lag and the external `apl20_ros/autopilot_node`.
   Its tune is `apl20_ros/config/x650.yaml`.

The external DDS controller requires Pegasus HIL non-lockstep mode. A DDS
OFFBOARD transition can pause one PX4 actuator cycle; synchronous lockstep then
deadlocks waiting for the reply. Keep lockstep enabled for the original PX4-owned
examples and disable it only for this wall-clock external-controller path.

The validated X650 steady hover command is `0.4800039` for the authored `3.5 kg`
plant. The July 2026 free-flight run held the PX4-local `1.5 m` setpoint with
`5.1 mm` altitude standard deviation and `1.52 cm` mean 3D tracking error. Isaac
ground truth was also steady but centered at `1.81577 m`, exposing an unresolved
approximately `+0.314 m` PX4 HIL vertical-estimator datum offset. Do not hide
that estimator issue by retuning the controller or claim absolute-altitude
agreement until the HIL barometer/GPS datum is corrected.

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

Two additional staged research paths also remain outside the production kernel:

- `getting-started/rl/simplified_slung/geometric_residual_ppo/` is the bounded
  multi-UAV geometric-controller residual experiment. Read its `PROGRESS.md` and
  `TESTING_PLAN.md` before changing it. It is still mid-stability-tuning and is
  not a validated result.
- `getting-started/rl/x650_variable_slung/` is the Isaac/PhysX migration using
  the real X650 USD, a PhysX prismatic winch, and rsl_rl PPO. Follow
  `docs/slung-load/ppo-training-and-simulation.md` and the checkpoint provenance
  below.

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
