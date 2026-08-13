# Variable-length slung-load progress

Last updated: 2026-07-30

## Current controller decision

Use the nominal multi-UAV geometric tracking controller in
`geometric_residual_ppo/paper_sim/controller.py`. Do not use a learned residual
checkpoint as the controller: neither completed three-seed residual-PPO design
passed the predefined paired acceptance gate. Direct-control MUAV PPO also
collapsed to zero survival in every completed configuration. These PPO branches
remain research records, while the geometric tracking controller is the current
required analytical multi-UAV controller.

The causal velocity-only UDE gate has also completed three 600,000-step seeds
and is accepted for the analytical synthetic-sensor model: all paired
50-episode evaluations had zero terminations and improved position, payload
attitude, and cable length. The following non-reduced lift/SO(3) realization is
not accepted. Its fallback survives the tested hard seeds at 2% payload
mass/inertia uncertainty but fails from 5% upward. Two short 2%-uncertainty PPO
probes then failed the paired performance gate: the shared-gate policy traded a
`2.763%` position improvement for `0.514%` worse attitude and `7.753%` worse
cable RMSE, while the split transverse/parallel policy learned an almost-zero
gate and provided no improvement. Do not launch a long physical PPO run; first
make the geometric realization robust over the original 10% payload-parameter
distribution. These are analytical results, not Isaac/PhysX validation.

### Measured-`d_j` PPO gate (2026-07-29)

Decision: keep the nominal geometric tracking controller intact and give PPO
only three nonnegative compensation gates, one per cable. The measured
disturbance is magnitude-bounded, low-pass filtered with `tau = 0.15 s`, rate
limited to `1.0` disturbance unit/s, held through measurement dropouts, and
ramped in over `1.0 s`. The policy cannot apply more than 50% of the filtered
estimate. Minimum action recovers the disturbed geometric-controller baseline
exactly.

The channel mapping and sign match the sibling validated UDE implementation:
`Xi_j @ d_j` enters cable swing acceleration and `n_j^T d_j` enters cable-
length acceleration; compensation subtracts those terms. The PPO observation
contains the filtered `d_j`, previous gates, and measurement-valid flag. It
does not command payload acceleration or replace the geometric controller.

Files:

- `geometric_ppo/disturbance_env.py`: disturbed plant, measurement filter,
  safety bounds, and PPO gate;
- `geometric_ppo/train_disturbance.py`: PPO training entry point;
- `geometric_ppo/evaluate_disturbance.py`: paired policy/baseline evaluation.

Checkpoint:

- preliminary CPU probe:
  `train_out/dj_gated_ppo_probe2/final_model.zip`, trained for `16,384` steps
  with four environments and 10-second episodes.

Metrics:

- 10 paired unseen 10-second episodes beginning at seed `1000`: zero failures;
  mean gate `0.217`; position RMS `0.19763 m` versus `0.19795 m` (`0.16%`
  lower); mean attitude `1.279 deg` versus `1.391 deg` (`8.1%` lower); cable-
  length RMS `0.01789 m` versus `0.02273 m` (`21.3%` lower);
- five paired unseen 50-second episodes beginning at seed `2000`: zero
  failures; mean gate `0.230`; position RMS `0.12486 m` versus `0.12672 m`
  (`1.46%` lower); mean attitude `0.598 deg` versus `0.734 deg` (`18.5%`
  lower); cable-length RMS `0.02081 m` versus `0.02699 m` (`22.9%` lower).

Plot path: none yet. Evaluation JSON files are under
`train_out/dj_gated_ppo_probe2/`.

Caveat on the preliminary checkpoint: it used a single short CPU training seed,
five long evaluation episodes, and 10-second training episodes. It established
the learning signal but is superseded by the validation result below.

Full validation completed on 2026-07-29 from detached tmux session
`isaacflight_dj_ppo` using `run_dj_gated_validation.sh`. Seeds `17`, `29`, and
`43` each trained for 600,000 steps with 50-second episodes, then ran 50 paired
unseen 50-second evaluations beginning at seed `1000`. All three passed the
predefined gate with zero policy or baseline safety terminations:

| Training seed | Position change | Position wins | Attitude change | Attitude wins | Cable change | Cable wins |
|---|---:|---:|---:|---:|---:|---:|
| 17 | -0.258% | 90% | -16.47% | 92% | -19.39% | 100% |
| 29 | -0.240% | 92% | -13.82% | 86% | -17.55% | 100% |
| 43 | -0.271% | 96% | -16.59% | 92% | -19.92% | 100% |

Validated checkpoint directories:

- `train_out/dj_gated_ppo_validation_seed17/final_model.zip`;
- `train_out/dj_gated_ppo_validation_seed29/final_model.zip`;
- `train_out/dj_gated_ppo_validation_seed43/final_model.zip`.

Aggregate result:
`train_out/dj_gated_ppo_validation_summary.md`; paired evaluation JSON files
are stored in each seed directory. Plot path: none. The complete console log is
`train_out/dj_gated_ppo_validation.log`.

Decision: accept filtered, bounded PPO gating of measured `d_j` as the current
analytically validated disturbance augmentation. The nominal geometric
tracking controller remains the underlying controller and minimum-action
fallback; the earlier six-dimensional acceleration-residual policies remain
rejected. This result is confined to the analytical control-affine plant with
synthetic bounded measurement noise/dropout and is not an Isaac/PhysX, onboard-
sensor, or hardware validation.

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

## Added analytical MUAV branch matched to the SciTech CCM setup

Decision: add a separate analytical PPO branch for the multi-drone payload-
attitude model from `/home/fsc-jupiter/Source/SciTech-2027-CCM`, using the same
plant parameters and default circular reference rather than approximating them
inside the single-drone variable-length prototype.

Update on 2026-07-14: switch the MUAV branch from residual PPO around the exact
CCM feedforward control to pure PPO direct control, matching the user's request
and the simplified single-drone setup. The CCM derivation remains only the
trajectory/reference source.

Update on 2026-07-14, later: expose MUAV actor/critic size, initial exploration
standard deviation, PPO clip, KL target, learning rate, rollout horizon, and
 epoch/minibatch counts as CLI tuning knobs in `train_muav.py`, then probe two
smaller-network pure-PPO presets on GPU.

Update on 2026-07-14, latest: after the pure-PPO long run, two tuning probes,
and one architecture probe, the main conclusion is that architecture and PPO
hyperparameter changes improve early behavior but do not remove the eventual
zero-survival collapse. This direct-control approach is no longer the selected
controller; use the geometric tracking controller identified above.

Files:

- `muav_dynamics.py`: fixed-length 3-drone reduced MUAV plant and exact CCM
  circular / hover / yaw-aligned / gate references
- `muav_env.py`: pure-PPO direct-control environment over the CCM trajectory
- `train_muav.py`, `play_muav.py`: rsl_rl entry points

Parameter and trajectory match:

- payload mass `m_p = 1.0 kg`
- payload inertia `diag(0.6, 0.6, 0.8) kg m^2`
- three equal drones with `m_i = 1.5 kg`
- equilateral anchor geometry with `t_x = 1.0 m`
- fixed cable lengths `l_i = 0.9 m`
- default reference `r_c = 1.5 m`, `omega_c = 0.2 rad/s`, identity payload
  attitude, matching `planner_MUAV.circular_trajectory_generator`

Checkpoint:

- pure-PPO smoke checkpoint:
  `train_out/muav_slung_pureppo_smoke/model_0.pt`.
- pure-PPO GPU training run started in
  `train_out/muav_slung_pureppo_gpu/`; final checkpoint:
  `train_out/muav_slung_pureppo_gpu/model_599.pt`.
- tuned pure-PPO probe checkpoints:
  `train_out/muav_slung_pureppo_tuned_probe1/model_19.pt` and
  `train_out/muav_slung_pureppo_tuned_probe2/model_19.pt`.
- architecture pure-PPO probe checkpoint:
  `train_out/muav_slung_pureppo_arch_probe1/model_19.pt`.
Metrics:

- pure-PPO smoke training boot completed for 1 iteration with
  `--device cpu --num_envs 32 --steps 8`; rsl_rl built the direct-control
  actor/critic with observation size `42` and action size `9`, and the run
  completed without numerical failure;
- first pure-PPO GPU circular training run with
  `--device cuda:0 --num_envs 2048 --iterations 600 --steps 64` started
  cleanly and sustained about `63k-72k` steps/s, but the early learning signal
  is poor: by iteration 4 timeout survival had already dropped to `0.0`, and
  through iteration 15 it remained `0.0` with payload RMS fluctuating roughly
  between `0.39 m` and `1.41 m`, attitude RMS around `0.18-0.50 rad`, and
  maximum `||r_j||` staying near the hard limit at about `0.84-0.85`;
- that same pure-PPO GPU run completed all 600 iterations in about `18m42s`
  and ended at `model_599.pt`, but it never recovered timeout survival:
  iteration 599 still had survival `0.0`, payload RMS about `0.702 m`,
  attitude RMS about `0.387 rad`, and maximum `||r_j||` about `0.854`, so this
  is a completed direct-control run, not a good checkpoint;
- first tuned pure-PPO GPU probe used:
  actor `[128, 128]`, critic `[256, 256]`, `init_std=0.02`,
  `steps=32`, `learning_rate=5e-5`, `clip=0.05`, and `desired_kl=0.003`.
  It started materially better than the untuned run: survival stayed `1.0`
  through iteration 2 and payload RMS was still only about `0.175 m` at
  iteration 7. It still collapsed by iteration 7, but over 20 iterations it
  remained noticeably better than the baseline pure-PPO run, ending with
  survival `0.0`, payload RMS about `0.399 m`, attitude RMS about `0.572 rad`,
  and maximum `||r_j||` about `0.855`;
- second tuned pure-PPO GPU probe used:
  actor `[64, 64]`, critic `[256, 256]`, `init_std=0.01`,
  `learning_rate=3e-5`, `clip=0.03`, and `desired_kl=0.002`.
  It made the earliest iterations even cleaner, but the policy became more
  brittle later; by iteration 19 it had survival `0.0`, payload RMS about
  `1.145 m`, attitude RMS about `0.501 rad`, and maximum `||r_j||` about
  `0.852`. This was worse than the first tuned preset;
- architecture pure-PPO GPU probe used:
  actor `[128, 128, 64]`, critic `[512, 256, 256]`, `init_std=0.02`,
  `steps=32`, `learning_rate=5e-5`, `clip=0.05`, and `desired_kl=0.003`.
  This is the strongest pure-PPO probe so far. It kept survival at `1.0`
  through iteration 3, still held about `0.54` survival at iteration 4,
  and had payload RMS only about `0.078 m` with attitude RMS about
  `0.101 rad` at that point. It still collapsed to survival `0.0` by
  iteration 8, but over 20 iterations it finished materially better than the
  earlier pure-PPO probes, ending with payload RMS about `0.648 m`,
  attitude RMS about `0.605 rad`, and maximum `||r_j||` about `0.854`;
- zero-residual finite-step smoke check passed in `muav_env.py`;
- reference-only circular rollout over the full `3142`-step episode stayed
  stable with no termination, payload max position error about `0.052 m`,
  attitude error effectively zero, and maximum cable-chart norm about `0.006`;
- historical residual-controller CPU probe with residual bounds
  `z_residual_max=0.2`, `tau_residual_max=1.0`:
  `train_out/muav_slung_ccm_cpu/model_60.pt` before manual stop;
  by iteration 60, timeout survival had collapsed to `0.0`, with
  payload RMS about `1.94 m`, attitude RMS about `0.63 rad`, and
  maximum `||r_j||` about `0.79`;
- historical tightened residual-controller CPU probe with residual bounds
  `z_residual_max=0.05`, `tau_residual_max=0.25` and actor
  `init_std=0.2`:
  checkpoint `train_out/muav_slung_ccm_cpu_probe_tight/model_19.pt`;
  by iteration 19, timeout survival was still `0.0`, with payload RMS
  about `2.42 m`, attitude RMS about `0.59 rad`, and maximum
  `||r_j||` about `0.28`.
- historical residual-controller interactive GPU circular probe from the user's shell with
  `--device cuda:0 --num_envs 2048 --steps 64`:
  iterations 0 through 3 remained healthy before manual interruption,
  with 100% timeout survival throughout, payload RMS rising only from
  about `0.043 m` to `0.155 m`, attitude RMS from about `0.009 rad` to
  `0.077 rad`, and maximum `||r_j||` from about `0.054` to `0.093`.
  Through those first four iterations, this GPU run looked materially
  better than the CPU probes.
- historical residual-controller second GPU circular probe with tighter residual bounds
  `z_action_max` not yet active there, narrower reset noise,
  stronger effort/tracking reward, and actor `init_std=0.05`:
  iterations 0 through 7 kept 100% timeout survival, with payload RMS
  still only about `0.224 m` and attitude RMS about `0.157 rad` at
  iteration 7; collapse then began around iteration 9, with timeout
  survival dropping to about `0.43`, then below `0.1` by iteration 11,
  and reaching `0.0` at iteration 18 while payload RMS grew to about
  `2.08 m`.
- historical residual-controller conservative PPO probe with lower learning rate, smaller clip, fewer epochs,
  and zero entropy regularization:
  `train_out/muav_slung_ccm_gpu_probe_conservative1/model_19.pt`;
  it reproduced essentially the same failure pattern as the second GPU probe,
  so PPO optimizer damping alone did not solve the collapse.
- zero-residual evaluation under the actual noisy reset distribution
  terminated every episode, with mean timeout survival `0.0`, payload RMS about
  `2.39 m`, and attitude RMS about `0.54 rad`; this showed the reference-only
  controller is stable only on the exact orbit manifold and does not recover the
  current reset perturbations by itself.
- historical residual-controller GPU circular probe after adding a reset-noise curriculum from
  `5% -> 100%` of the current perturbation envelope over
  `20,000,000` environment steps:
  `train_out/muav_slung_ccm_gpu_probe_curriculum1/model_19.pt`;
  iterations 0 through 11 kept 100% timeout survival, iteration 12 still held
  about `0.98`, and the first sharp collapse moved to iteration 13 with
  payload RMS about `1.09 m` and survival about `0.23`. By iteration 19,
  timeout survival was still about `0.05` with payload RMS about `1.52 m`.

Plot path: none yet.

Caveat: this MUAV branch intentionally mirrors the SciTech CCM training
plant, which keeps cable lengths fixed. It is therefore not directly
comparable to the variable-length single-drone results above and must not be
presented as a solved variable-length multi-drone PPO result. The historical
residual-controller probes and later pure direct-control runs are not directly
comparable. The completed direct-control run and all tuning probes eventually
reached zero survival; none is an approved controller or checkpoint. The
deeper/wider architecture improved early survival but did not change that
outcome.

Decision: stop direct-control PPO tuning and use the nominal geometric tracking
controller. The evidence shows that direct PPO is being asked to learn both
fast inner-loop stabilization and outer-loop tracking simultaneously. Any
future PPO study must preserve the geometric controller and be evaluated as an
optional bounded augmentation; it does not replace the controller unless it
passes the predefined multi-seed paired gate.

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
- `muav_dynamics.py`: SciTech-matched 3-drone fixed-length MUAV plant
- `muav_env.py`: MUAV pure direct-control PPO environment (failed research branch)
- `train_muav.py`, `play_muav.py`: MUAV PPO entry points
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
`--angular-residual-limit` was cut `0.5 -> 0.15`. `run_attitude_fix.sh` ran the
identical three-seed/600k-step protocol with these settings under
`train_out/geometric_residual_ppo_attitude_fix_seed<seed>/`; its completed
aggregate result is recorded below.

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
corrector with no way to tell *why* attitude is off. The operational decision
is therefore to retain the nominal geometric tracking controller and reject
the tested residual policies. An explicit fast parametric mass/inertia estimate
(in the spirit of `automatica_simulation`'s `structured_adaptive.py`) is a
possible future research augmentation, not the current controller and not a
reason to delay use of the geometric controller.

### Disturbance-gated geometric controller (2026-07-30)

The separate measured-`d_j` PPO gate completed three independent 600k-step
runs and passed all 50-paired-episode gates with zero safety terminations. It
improved mean position by `0.24-0.27%`, attitude by `13.8-16.6%`, and cable
length by `17.5-19.9%`. The nominal geometric controller remains the controller
and minimum-action fallback; this is an accepted analytical augmentation only.

The next-fidelity design obtains `d_j` from a causal velocity-only UDE
with 40 ms sensor delay, noisy kinematic rate channels, and 2% dropout. Its
16,384-step probe passed five paired 50-second episodes with zero terminations
and changed position/attitude/cable error by `-0.349%`, `-18.12%`, and
`-22.22%`, respectively. The full three-seed 600k-step validation then passed
all 50-paired-episode gates with zero terminations. Across seeds, position
improved `0.229-0.263%`, attitude `13.58-15.86%`, and cable length
`17.84-20.49%`; respective paired win-rate ranges were `90-94%`, `88-92%`, and
`100%`. Checkpoints are under
`train_out/dj_ude_gated_ppo_validation_seed<seed>/`, the aggregate result is
`train_out/dj_ude_gated_ppo_validation_summary.md`, and the complete log is
`train_out/dj_ude_gated_ppo_validation.log`. No plot was generated. The causal
estimator plus bounded gate is accepted for this synthetic-sensor analytical
model, but it is not an Isaac/PhysX, flight-computer timing, or hardware result.

The next non-reduced physical lift/attitude gate is stable nominally, but
payload parameter mismatch limits its current robust envelope. Hard seeds
survive 10 seconds at 2% mass/inertia uncertainty and fail at 5% around
8.3 seconds, with 10% failures at 5.1-5.6 seconds. Bounded UDE payload-channel
cancellation and stronger attitude gains do not remove this boundary. The
control-affine checkpoint transfers safely at 2% but fails the paired
performance gate (`-1.484%` position, `+0.185%` attitude, `+6.497%` cable).
An 8,192-step 2%-uncertainty physical PPO probe also failed: position improved
`2.763%`, but attitude and cable RMSE worsened `0.514%` and `7.753%`. A second
8,192-step probe split transverse and parallel `d_j` gates and used a
safe-centered action mapping. It learned to opt out (mean gate `4.12e-5`) and
failed the paired win-rate/non-regression gate despite zero terminations.
Artifacts are under `train_out/dj_ude_physical_ppo_probe1/` and
`train_out/dj_ude_physical_channels_ppo_probe1/`. No long physical run is
approved. This is not PhysX, and stabilizing the geometric fallback across the
original 10% payload mass/inertia distribution is the open problem.
