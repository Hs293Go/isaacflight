# Residual PPO for the multi-UAV geometric controller

This self-contained analytical research experiment augments the nominal
multi-UAV geometric controller with a six-dimensional residual PPO policy. It
is intentionally confined below `getting-started/rl/simplified_slung/`; it is
not an Isaac/PhysX production plant.

The PPO action is a bounded correction to desired payload linear and angular
acceleration before the controller's wrench allocator. A zero action recovers
the nominal geometric controller. There is no injected disturbance and the UDE
is disabled. At each episode reset, true payload mass and each principal
inertia are independently sampled within +/-10%, while the controller retains
its nominal parameters.

Small initial payload attitude (up to 8 degrees) and angular-rate (up to
0.15 rad/s per axis) perturbations excite the inertia uncertainty. Training
uses a circle reference and the analytical control-affine outer-loop plant.

## Validate

From this directory:

```bash
env -u PYTHONPATH ../../../../.venv/bin/python -m pytest -q
```

## Train or resume

```bash
env -u PYTHONPATH ../../../../.venv/bin/python -m geometric_ppo.train \
  --trajectory circle --uncertainty 0.10 --n-envs 4 \
  --timesteps 1000000 \
  --output ../../../../train_out/geometric_residual_ppo_10pct
```

Resume from a checkpoint:

```bash
env -u PYTHONPATH ../../../../.venv/bin/python -m geometric_ppo.train \
  --resume ../../../../train_out/geometric_residual_ppo_10pct/final_model.zip \
  --output ../../../../train_out/geometric_residual_ppo_10pct_continue \
  --n-envs 4 --timesteps 1000000
```

## Evaluate

```bash
env -u PYTHONPATH ../../../../.venv/bin/python -m geometric_ppo.evaluate \
  ../../../../train_out/geometric_residual_ppo_10pct/checkpoints/residual_ppo_506144_steps.zip \
  --episodes 50 --seed 1000 \
  --output ../../../../train_out/geometric_residual_ppo_10pct/evaluation_500k_50.json
```

The 500k checkpoint reduced position RMSE from `0.18546 m` to `0.03709 m`
over 50 paired randomized episodes, but increased mean payload attitude error
from `0.394 deg` to `1.687 deg`. It is therefore a position-first result, not a
uniform improvement. Increase attitude weighting before claiming balanced
pose-tracking improvement.

## Export plots

```bash
MPLCONFIGDIR=/tmp/matplotlib env -u PYTHONPATH \
  ../../../../.venv/bin/python -m geometric_ppo.plot_results \
  --model ../../../../train_out/geometric_residual_ppo_10pct/checkpoints/residual_ppo_506144_steps.zip \
  --evaluation ../../../../train_out/geometric_residual_ppo_10pct/evaluation_500k_50.json \
  --tensorboard ../../../../train_out/geometric_residual_ppo_10pct/tensorboard \
  --output ../../../../train_out/geometric_residual_ppo_10pct/plots
```

The trained models and plots live under `train_out/`, which is gitignored and
must be transferred separately from the source code.

## Safe 50-second residual experiment

The first policy improved the initial position transient but introduced
persistent position and attitude oscillations during a 50-second rollout. The
next experiment therefore uses smaller residual limits (`0.5 m/s^2` and
`0.5 rad/s^2`), a `0.10 s` action filter, randomized circle phase, and a paired
reward that measures improvement over a synchronized geometric-controller
rollout. See `TESTING_PLAN.md` for the fixed acceptance criteria.

Run the complete three-seed train/evaluate/plot sequence with:

```bash
./run_overnight.sh
```

Outputs are written under
`train_out/geometric_residual_ppo_safe_50s_seed{17,29,43}/`, with an aggregate
verdict in `train_out/geometric_residual_ppo_safe_50s_summary.md`.

**Result: all three seeds FAILED.** Position was roughly flat (-4.7% to
+3.3%), but attitude error was 158-660% worse than the geometric baseline on
every seed — a single shared action scale/cost weight across the linear and
angular residual halves let PPO trade attitude for position. See
`TESTING_PLAN.md` for the numbers and root-cause discussion.

## Attitude-weighted redesign

`RewardWeights` now penalizes the linear and angular residual halves
independently (`action_linear`/`action_angular`,
`action_rate_linear`/`action_rate_angular`), the attitude tracking weight is
raised `1.0 -> 4.0`, and the angular residual authority is cut
`0.5 -> 0.15 rad/s^2`. Rerun the identical three-seed protocol with:

```bash
./run_attitude_fix.sh
```

Outputs land under
`train_out/geometric_residual_ppo_attitude_fix_seed{17,29,43}/`, with an
aggregate verdict in
`train_out/geometric_residual_ppo_attitude_fix_summary.md`. Do not claim a
result until that file exists and every seed's `pass` field is checked.

**Result: still FAILED, but the gap shrank ~7-8x.** Attitude regression fell
from `158-660%` to `22-37%` worse than baseline (position roughly flat to
improved), but attitude win-rate stayed `0%` on every seed — direction
confirmed, magnitude insufficient. See `TESTING_PLAN.md` for the full numbers
and the recommended next step (an explicit parametric mass/inertia estimate as
an auxiliary observation, not further weight/limit tuning).
