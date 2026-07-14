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
