# Residual PPO for the multi-UAV geometric controller

> **Current decision:** use the nominal geometric tracking controller. No
> residual-PPO checkpoint passed the three-seed paired acceptance gate, so the
> trained residual policies are research artifacts and are not approved
> controllers. The separate measured-`d_j` gating design described below did
> pass its three-seed analytical gate; it augments rather than replaces the
> geometric controller.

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
`train_out/geometric_residual_ppo_attitude_fix_summary.md`. The run is complete;
the aggregate failure is recorded below.

**Result: still FAILED, but the gap shrank ~7-8x.** Attitude regression fell
from `158-660%` to `22-37%` worse than baseline (position roughly flat to
improved), but attitude win-rate stayed `0%` on every seed — direction
confirmed, magnitude insufficient. See `TESTING_PLAN.md` for the full numbers.
The operational result is to retain the nominal geometric controller. An
explicit parametric mass/inertia estimate could be studied later as an
auxiliary observation, but that is optional research rather than the current
controller selection.

## Measured-`d_j` compensation gate

`geometric_ppo/disturbance_env.py` is a separate experiment that does not use
the rejected six-dimensional acceleration residual. PPO selects only one
nonnegative compensation gate per cable. Measurements are bounded, filtered,
rate limited, held through dropouts, and ramped in; total compensation is
capped at 50%. Action `-1` recovers the geometric-controller baseline exactly.

Train a probe with:

```bash
env -u PYTHONPATH ../../../../.venv/bin/python \
  -m geometric_ppo.train_disturbance \
  --device cpu --n-envs 4 --timesteps 16384 --episode-seconds 10 \
  --output ../../../../train_out/dj_gated_ppo_probe2
```

Evaluate paired long rollouts with:

```bash
env -u PYTHONPATH ../../../../.venv/bin/python \
  -m geometric_ppo.evaluate_disturbance \
  ../../../../train_out/dj_gated_ppo_probe2/final_model.zip \
  --episodes 5 --seed 2000 --episode-seconds 50 \
  --output ../../../../train_out/dj_gated_ppo_probe2/evaluation_50s_5.json
```

The first 16,384-step CPU probe had zero failures in five unseen paired
50-second episodes. Relative to geometric control without disturbance
compensation, it reduced position RMS by `1.46%`, mean attitude error by
`18.5%`, and cable-length RMS by `22.9%`, with mean compensation gate `0.230`.
That preliminary checkpoint is superseded by the full validation below.

Run the complete three-seed validation in a detached tmux session with:

```bash
tmux new-session -d -s isaacflight_dj_ppo \
  "./run_dj_gated_validation.sh > \
  ../../../../train_out/dj_gated_ppo_validation.log 2>&1"
```

Monitor it with:

```bash
tmux attach -t isaacflight_dj_ppo
tail -f ../../../../train_out/dj_gated_ppo_validation.log
```

The 2026-07-29 run completed seeds `17`, `29`, and `43` at 600,000 steps each,
followed by 50 paired unseen 50-second episodes per seed. All three passed:

| Seed | Position | Position wins | Attitude | Attitude wins | Cable | Cable wins |
|---|---:|---:|---:|---:|---:|---:|
| 17 | -0.258% | 90% | -16.47% | 92% | -19.39% | 100% |
| 29 | -0.240% | 92% | -13.82% | 86% | -17.55% | 100% |
| 43 | -0.271% | 96% | -16.59% | 92% | -19.92% | 100% |

The summary is `train_out/dj_gated_ppo_validation_summary.md`, and each
`train_out/dj_gated_ppo_validation_seed<seed>/` directory contains its final
checkpoint and paired evaluation JSON. The measured-`d_j` gate is accepted for
the analytical plant. It is not yet validated against Isaac/PhysX, real sensor
noise/delay, or hardware, and it does not replace the geometric controller.

## Causal UDE `d_j` estimate

`geometric_ppo/estimated_disturbance_env.py` removes policy access to measured
`d_j`. Its velocity-only UDE consumes delayed/noisy payload and cable
kinematics plus the applied control, while true disturbance remains available
only for diagnostics. The estimate passes through the same bounded
filter/rate/ramp/dropout chain used by the accepted measured-`d_j` experiment.

A 16,384-step CPU probe passed five paired 50-second episodes with zero
terminations: position RMSE changed by `-0.349%`, attitude error by `-18.12%`,
and cable-length RMSE by `-22.22%`; every paired metric won all five episodes
and the mean gate was `0.234`. The checkpoint and evaluations are under
`train_out/dj_ude_gated_ppo_probe1/`.

Reproduce the full three-seed validation in detached tmux with:

```bash
tmux new-session -d -s isaacflight_dj_ude_ppo \
  "./run_dj_ude_validation.sh > \
  ../../../../train_out/dj_ude_gated_ppo_validation.log 2>&1"
```

Monitor without stopping it:

```bash
tmux attach -t isaacflight_dj_ude_ppo
tail -f ../../../../train_out/dj_ude_gated_ppo_validation.log
```

The completed run used a 40 ms causal delay, noisy velocity/rate channels, and
2% dropout. All three 600,000-step seeds passed 50 paired unseen 50-second
episodes with zero terminations:

| Seed | Position | Position wins | Attitude | Attitude wins | Cable | Cable wins | Mean gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | -0.243% | 90% | -15.86% | 88% | -19.35% | 100% | 0.199 |
| 29 | -0.229% | 92% | -13.58% | 92% | -17.84% | 100% | 0.189 |
| 43 | -0.263% | 94% | -15.52% | 92% | -20.49% | 100% | 0.212 |

Outputs are under
`train_out/dj_ude_gated_ppo_validation_seed{17,29,43}/`, with the aggregate
verdict in `train_out/dj_ude_gated_ppo_validation_summary.md`. This accepts the
causal estimator plus bounded gate only for the analytical synthetic-sensor
model. It is not Isaac/PhysX, flight-computer timing, or hardware evidence.

## Non-reduced physical lift/attitude gate

Use `--disturbance-source ude-physical` to replace the control-affine plant
with recovered per-UAV lift vectors and geometric SO(3) attitude realization.
The policy interface, causal UDE, compensation bounds, and minimum-action
fallback remain unchanged.

The nominal realization is stable, but the full 10% payload mass/inertia
distribution is not: two hard seeds fail at 5.1-5.6 seconds even after
inner-loop gain sweeps and bounded payload `d_p`/`d_r` cancellation. Those
seeds survive at 2% and fail at 5% around 8.3 seconds. Do not interpret the
10% termination as a PPO exploration problem.

The accepted control-affine checkpoint was safe but failed performance
zero-shot at 2% over five paired 10-second episodes: position `-1.484%`,
attitude `+0.185%`, and cable `+6.497%`, with zero terminations.

The first 8,192-step physical-specific PPO probe also failed its paired gate:
position improved `2.763%`, but attitude worsened `0.514%` and cable RMSE
worsened `7.753%`. A second 8,192-step probe used
`--disturbance-source ude-physical-channels` to give PPO separate transverse
and parallel gates per cable. Its safe-centered action mapping makes every
nonpositive action exact fallback and requires a positive action to opt in.
The learned policy selected an almost-zero mean gate (`4.12e-5`) and was
indistinguishable from fallback: position `+0.000021%`, attitude `-0.000093%`,
and cable `+0.001784%`. It also failed the win-rate/non-regression gate.

Completed artifacts are:

- `train_out/dj_ude_physical_ppo_probe1/`;
- `train_out/dj_ude_physical_channels_ppo_probe1/`.

Do not start a long physical PPO run. The geometric fallback must first be made
robust to the original 10% payload mass/inertia distribution; the measured hard
seeds survive at 2% but fail from 5% upward. This is still an analytical
non-reduced gate, not an Isaac/PhysX result.
