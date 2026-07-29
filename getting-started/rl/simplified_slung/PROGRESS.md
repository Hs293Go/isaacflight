# Variable-length slung-load progress

Last updated: 2026-07-14

## Objective and scope

This directory contains the analytical, torch-batched PPO experiment for the
variable-length slung-load system derived in
`/home/longhao/source/JGCD-paper-longhao/support_document.tex`. The first PhysX
migration now lives separately in `getting-started/rl/x650_variable_slung/` and
the Isaac-Lab layer; the analytical plant remains confined here. The progression
is:

1. Simplified system with effective control inputs.
2. Full system without effective-control substitution.
3. Increase fidelity gradually, then migrate the validated design to an
   Isaac/PhysX articulation model (initial environment now implemented).

The cable length is handled by a separate scalar PD plus filtered L1-style
matched-disturbance loop. PPO controls the remaining system. Cable-angle safety
uses `||r|| < 0.7`, with a CBF beginning intervention at `||r|| = 0.65`.

## Current analytical model

The integrated 12-state vector is:

```text
[r(2), r_dot(2), l, l_dot, payload_position(3), payload_velocity(3)]
```

The upper cable chart is:

```text
n = [r_x, r_y, sqrt(1 - r^T r)]
x_q = x_p + l n
```

Two environments share the same analytical dynamics:

- `env.py`: PPO requests effective inputs `[z_x, z_y, tau/m_p]`.
- `full_env.py`: PPO requests bounded physical residuals on
  `[f_L/m_q (3), tau/m_p]` around the nonzero hover equilibrium.

For the full system, the physical equations are evaluated directly:

```text
x_p_ddot = -g e3 + n (tau/m_p)
r_ddot   = transverse_drift + (B^T B)^-1 B^T (f_L/m_q) / l
l_ddot   = length_drift + n^T(f_L/m_q)
           - ((m_p + m_q)/m_q)(tau/m_p)
```

The HOCBF projects the actual transverse acceleration and limits it to
`||z|| <= 2.5 s^-2` in the full system. Applied lift and tension are clamped
again after the CBF reconstruction.

## First Isaac/PhysX PPO environment

The first X650 environment has completed live GPU smoke testing, a 300-iteration
PPO run, and deterministic circle evaluation. It contains:

- the external Pegasus X650 USD, without modifying the Pegasus repository;
- a two-rod cable with passive hook/payload spherical joints and an
  extension-positive prismatic winch constrained to `[0.6, 1.4] m` total length;
- the bench-identified X650 motor curve and exact first-order rotor-speed lag,
  advanced at every `0.004 s` PhysX substep;
- four PPO rotor-throttle residuals around loaded hover at `125 Hz`, with actual
  rotor speeds included in the 41-value observation;
- an independent PD + filtered L1-style winch controller with a `15 N` effort
  limit;
- circle and level-drone tilted-figure-eight references;
- a steep cable-angle penalty above `||r|| = 0.5` and independent termination at
  `||r|| >= 0.7`.

The safety term is currently a learned penalty plus hard episode termination,
not a formal runtime safety filter. It must not be described as a hardware-level
guarantee.

Live validation exposed and corrected four important integration errors:

- the four rotor links in the X650 USD have a different tensor ordering from the
  original configuration;
- PhysX selects `rod_a`, not the drone, as the articulation root, so vehicle state
  and reset placement must explicitly use the configured drone body;
- zeroing the hook's three spherical coordinates aligns the drone with the
  rod-root frame and turns the X650 upside down; reset must preserve the authored
  `pi` rotation about hook X;
- the Pegasus X650 applies thrust along rotor-link local `+Z`. The earlier local
  `-Z` compensation only made the inverted vehicle fly and was not a valid frame
  correction;
- propeller visuals require direct velocities on revolute joints `joint0` through
  `joint3`; force application alone does not rotate their meshes.

A 100-step static loaded-hover smoke test after the upright-frame correction had
no termination, cable length `[1.000, 1.000] m`, winch force
`[5.541, 5.550] N`, and maximum `||r|| = 0.052`. The body reset quaternion was
identity rather than a 180-degree X rotation. The visual joints reached about
`+/-99.98 rad/s` in counter-rotating pairs.

The upright circle policy used 256 environments for 600 total PPO iterations:
300 from scratch followed by 300 resumed iterations. Each stage collected
2,457,600 samples at about 15,000 steps/s. The final mean training episode length
was 1,499 steps, the configured time limit.

Valid checkpoint and deterministic evaluation:

- checkpoint:
  `train_out/x650_variable_slung_circle_v4_upright_continue/model_598.pt`;
- 64-environment, 1,500-step circle evaluation: 100% failure-free, payload RMS
  `0.077 m`, maximum `||r|| = 0.103`, cable range `[0.750, 1.250] m`, and zero
  ground/divergence/angle terminations;
- representative one-environment rollout: payload RMS `0.071 m`, maximum
  `||r|| = 0.082`, cable range `[0.750, 1.250] m`, 100% failure-free;
- plot:
  `train_out/x650_variable_slung_circle_v4_upright_continue/circle_rollout.png`.

All checkpoints through `x650_variable_slung_circle_v3` are invalid. The first
two used downward rotor thrust; v3 compensated with local `-Z` thrust while the
vehicle itself was upside down. Only the v4 upright checkpoints use the authored
Pegasus body orientation, local `+Z` thrust, and moving propeller joints.

Caveats: this is a single training seed with no domain randomization, wind, sensor
noise, or actuator-parameter randomization. Cable-angle safety remains a learned
penalty plus episode termination rather than a formal runtime guarantee. Isaac
Sim also reports exhausted inotify watches on this host; this is a host runtime
configuration warning, not a disk-space or model failure.

## Parameters and physical bounds

- Payload mass: `m_p = 0.300 kg`
- Drone mass: `m_q = 0.472 kg`
- Gravity: `g = 9.81 m/s^2`
- Hover lift-specific vector: `[0, 0, 16.045] m/s^2`
- Hover lift: `7.573 N`
- Hover tension-specific value: `9.81 m/s^2`
- Hover tension: `2.943 N`
- Horizontal lift residual: `+-35%` of hover lift
- Vertical lift interval: `75%` to `125%` of hover lift
- Tension interval: `70%` to `130%` of hover tension
- CBF radius: `0.65`
- Independent hard termination radius: `0.70`
- Cable hard interval: `0.6 m < l < 1.4 m`

An input-increment cost is active in the full environment. It removed the
tension chatter seen in early full-system checkpoints.

## Trajectories

### Circle

The original task is a circle with an independently varying cable length. It is
the trajectory used to train the current policies.

### Tilted figure-eight with level drone reference

The payload follows a Gerono lemniscate embedded in a plane tilted 25 degrees
about world x:

```text
u = R sin(theta)
v = (R/2) sin(2 theta)
x_p* = [u, cos(tilt) v, altitude + sin(tilt) v]
```

The desired cable direction is dynamically feasible for the payload reference:

```text
n* = (x_p_ddot* + g e3) / ||x_p_ddot* + g e3||
```

The cable schedule keeps the desired drone altitude constant:

```text
z_q* = altitude + l_nominal = 2.5 m
l* = (z_q* - z_p*) / n_z*
```

`dynamics.py` evaluates exact analytical length rate and acceleration using the
payload jerk and snap. At 25 degrees, the reference cable range is approximately
`0.795 m` to `1.220 m`, safely inside the hard interval. Tests verify that the
reconstructed desired drone altitude is exactly 2.5 m over a complete lap.

Important caveat: the current figure-eight result is zero-shot with a
circle-trained PPO policy. Its *reference* drone altitude is exactly level, but
the realized drone altitude still has several centimetres of error. Fine-tuning
on the figure-eight is required before claiming tight actual-altitude tracking.

## Checkpoints and measured results

### Simplified effective-input policy

- Checkpoint: `train_out/simplified_slung_first/model_308.pt`
- Circle evaluation over 1,024 environments:
  - Payload RMS: approximately `0.0321 m`
  - Maximum `||r||`: approximately `0.158`
  - Survival: `100%`

### Simplified level-drone tilted figure-eight, zero-shot

- Policy: circle-trained `train_out/simplified_slung_first/model_308.pt`
- Evaluation over 1,024 environments:
  - Payload RMS: `0.1407 m`
  - Maximum `||r||`: `0.2063`
  - CBF intervention: `0.18%`
  - Survival: `100%`
- Representative two-lap rollout:
  - Payload RMS: `0.1463 m`
  - Maximum `||r||`: `0.1372`
  - Drone reference altitude: exactly `2.500 m`
  - Realized altitude after the first second: `2.447 m` to `2.586 m`
- Plot:
  `train_out/simplified_slung_first/tilted_figure8_level_drone_rollout.png`

### Full physical-input policy

- Latest checkpoint: `train_out/full_slung_first/model_656.pt`
- This checkpoint was trained on the circle, not the figure-eight.
- Circle evaluation over 1,024 environments:
  - Payload RMS: `0.0297 m`
  - Maximum `||r||`: `0.1838`
  - CBF intervention: `0.51%`
  - Survival: `100%`
  - Lift-specific ranges:
    - x: `[-4.287, 3.733] m/s^2`
    - y: `[-3.849, 4.234] m/s^2`
    - z: `[12.034, 20.056] m/s^2`
  - Tension-specific range: `[6.867, 12.753] m/s^2`
- Circle plot: `train_out/full_slung_first/full_circle_rollout.png`

### Level-drone tilted figure-eight, zero-shot

- Policy: circle-trained `model_656.pt`
- Evaluation over 1,024 environments:
  - Payload RMS: `0.1301 m`
  - Maximum `||r||`: `0.2196`
  - CBF intervention: `0.73%`
  - Survival: `100%`
- Representative two-lap rollout:
  - Payload RMS: `0.1348 m`
  - Maximum `||r||`: `0.1558`
- Plot:
  `train_out/full_slung_first/tilted_figure8_level_drone_rollout.png`

Do not compare the figure-eight RMS directly with the trained circle RMS without
stating that the former is zero-shot and includes a new cable schedule.

## Important files

- `dynamics.py`: configuration, references, analytical equations, CBF, PD+L1
- `env.py`: simplified effective-input vectorized environment
- `full_env.py`: full physical-input vectorized environment
- `train.py`, `play.py`: simplified PPO entry points
- `train_full.py`, `play_full.py`: full-system PPO entry points
- `plot_circle.py`: circle or figure-eight rollout report
- `tests/test_simplified_slung.py`: torch-only dynamics and safety tests
- `../x650_variable_slung/train.py`: first PhysX/rsl_rl PPO entry point
- `../x650_variable_slung/smoke.py`: small articulation and finite-state smoke test
- `../../../src/isaacflight/lab/x650_slung_env.py`: rotor/winch DirectRLEnv
- `../../../src/isaacflight/examples/x650_slung_task.py`: PhysX task and references

## Reproduction commands

Run these from `getting-started/rl/simplified_slung`:

```bash
# Batch evaluation of the full policy on the level-drone figure-eight
env -u PYTHONPATH ../../../.venv/bin/python play_full.py \
  --device cpu --num_envs 1024 --trajectory tilted_figure8 \
  --log_dir ../../../train_out/full_slung_first

# Two-lap report plot
MPLCONFIGDIR=/tmp/matplotlib env -u PYTHONPATH \
  ../../../.venv/bin/python plot_circle.py --full \
  --device cpu --trajectory tilted_figure8 --laps 2 \
  --log_dir ../../../train_out/full_slung_first \
  --out ../../../train_out/full_slung_first/tilted_figure8_level_drone_rollout.png

# Simplified effective-input evaluation and plot
env -u PYTHONPATH ../../../.venv/bin/python play.py \
  --device cpu --num_envs 1024 --trajectory tilted_figure8 \
  --log_dir ../../../train_out/simplified_slung_first

MPLCONFIGDIR=/tmp/matplotlib env -u PYTHONPATH \
  ../../../.venv/bin/python plot_circle.py \
  --device cpu --trajectory tilted_figure8 --laps 2 \
  --log_dir ../../../train_out/simplified_slung_first \
  --out ../../../train_out/simplified_slung_first/tilted_figure8_level_drone_rollout.png

# Fine-tune from the circle policy when requested
env -u PYTHONPATH ../../../.venv/bin/python train_full.py \
  --device cpu --num_envs 1024 --trajectory tilted_figure8 \
  --resume ../../../train_out/full_slung_first/model_656.pt \
  --log_dir ../../../train_out/full_slung_figure8
```

From the repository root, run validation with:

```bash
env -u PYTHONPATH .venv/bin/pytest -q
```

Latest validation after the first corrected PhysX PPO run: `167 passed,
9 deselected`.

## Next recommended steps

1. Fine-tune PPO on `tilted_figure8` using the level-drone cable schedule.
2. Add realized drone-altitude error to evaluation summaries; decide whether it
   should also enter the reward or remain a consequence of payload/cable tracking.
3. Evaluate several random seeds and report mean, spread, and worst case rather
   than selecting a single favorable rollout.
4. Randomize tilt, radius, lap time, and cable disturbance if one policy should
   generalize across trajectory families.
5. Only after the analytical controller is stable, reproduce the model with an
   Isaac/PhysX rig.

## Multi-UAV geometric-controller residual PPO (2026-07-19)

A separate analytical experiment now lives in
`geometric_residual_ppo/`. It preserves the nominal geometric controller and
adds a bounded six-dimensional PPO correction to desired payload linear and
angular acceleration before wrench allocation. The UDE is disabled and no
disturbance is injected. True payload mass and the three principal inertias are
sampled independently within `+/-10%` per episode while the controller retains
its nominal model.

Training resumed from a smoke checkpoint and reached `1,009,664` cumulative
environment steps. Artifacts are under
`train_out/geometric_residual_ppo_10pct/`. On 50 paired unseen circle episodes
(seed range beginning at 1000), the recommended 500k checkpoint reported:

- checkpoint: `checkpoints/residual_ppo_506144_steps.zip`;
- position RMSE: `0.03709 m` PPO versus `0.18546 m` geometric baseline
  (`80.0%` lower);
- peak position error: `0.13506 m` versus `0.24768 m` (`45.5%` lower);
- mean payload attitude angle: `1.6868 deg` versus `0.3940 deg` (`328%`
  higher);
- survival: `100%` for both controllers;
- plot: `plots/rollout_seed_1000.png`;
- aggregate comparison: `plots/evaluation_comparison.png`;
- training curves: `plots/training_curves.png`.

This is a position-first result, not a uniform pose-tracking improvement. The
reward underweights attitude relative to translation, and the next run should
increase attitude weighting or restrict the angular residual before making a
balanced-control claim. It is also an analytical control-affine outer-loop
experiment, not an Isaac/PhysX validation.

### Safe 50-second residual redesign (2026-07-19)

A 50-second fixed-seed rollout exposed sustained residual-policy oscillations:
the geometric baseline settled near `0.01 m`, while PPO position error reached
approximately `0.10 m` periodically and payload attitude continued oscillating.
The residual design was therefore revised before further training:

- linear and angular residual limits reduced from `2.0` to `0.5`;
- exact first-order action filter with `0.10 s` time constant;
- 50-second episodes and randomized circle phase without an initial position
  discontinuity;
- synchronized zero-residual plant used to compute a baseline-relative reward;
- normalized action/action-rate weights increased to `0.05` and `0.10`;
- PPO discount increased from `0.995` to `0.9995`.

Seven focused tests pass. A 4,096-step smoke train and two complete 50-second
paired rollouts also completed without termination. As expected, this barely
trained smoke policy failed the performance gate (`+2.0%` position RMSE and
`+407.9%` mean attitude error relative to baseline); this validates that the
gate rejects a poor checkpoint. The predefined overnight protocol is in
`geometric_residual_ppo/TESTING_PLAN.md` and uses three independent 600k-step
seeds. Results must not be claimed until the aggregate paired evaluation is
complete.

### Overnight three-seed result: FAIL (2026-07-20)

All three seeds (`17`, `29`, `43`) failed the predefined acceptance gate over
the paired 50-episode evaluation:

| Seed | Position change | Position wins | Attitude change | Attitude wins |
|---|---:|---:|---:|---:|
| 17 | -4.7% | 100.0% | +158.3% | 0.0% |
| 29 | +3.3% | 22.0% | +660.0% | 0.0% |
| 43 | -3.5% | 62.0% | +581.9% | 0.0% |

Position is roughly flat to slightly improved, but attitude error is 158-660%
worse than the zero-residual geometric baseline on every seed: a single shared
action scale and cost weight across the linear and angular residual halves
lets PPO trade attitude for position, the same asymmetry that made
`automatica_simulation`'s L1/UDE torque channel converge slower than its force
channel (rotational excitation is intrinsically weaker than translational
excitation on this trajectory).

`geometric_ppo/env.py`'s `RewardWeights` now penalizes the linear and angular
residual halves independently, the attitude weight is raised `1.0 -> 4.0`, and
`--angular-residual-limit` is cut `0.5 -> 0.15`. `run_attitude_fix.sh` reruns
the identical three-seed/600k-step protocol with these settings under
`train_out/geometric_residual_ppo_attitude_fix_seed<seed>/`; do not claim a
result until that run's aggregate paired evaluation completes.

### Attitude-fix rerun result: still FAIL, gap shrank ~7-8x (2026-07-20)

| Seed | Position change | Position wins | Attitude change | Attitude wins |
|---|---:|---:|---:|---:|
| 17 | -0.3% | 38.0% | +21.8% | 0.0% |
| 29 | -3.2% | 84.0% | +36.8% | 0.0% |
| 43 | -9.6% | 90.0% | +23.3% | 0.0% |

All three seeds still fail the gate. Attitude regression fell from `158-660%`
to `22-37%` worse than the geometric baseline (seed 43 now individually
passes both position checks), but attitude win-rate is still `0%` on every
seed — the policy stopped losing by as much, it never actually wins. Splitting
the action/reward scale by channel and raising the attitude weight was the
right direction but is not sufficient: the residual remains a lumped
corrector with no way to tell *why* attitude is off. The next step, not yet
attempted, is to feed the policy an explicit fast parametric mass/inertia
estimate (in the spirit of `automatica_simulation`'s `structured_adaptive.py`)
as an auxiliary observation, rather than continuing to tune the attitude
weight or angular limit as a free parameter search.
