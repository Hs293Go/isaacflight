# Analytical variable-length slung load

This is the first PPO prototype for the simplified system in the JGCD support
document. It deliberately does **not** boot Isaac or use PhysX. The analytical
plant is kept in this downstream research example rather than isaacflight's
PhysX-only framework core.

The integrated state is

```text
[r(2), r_dot(2), l, l_dot, payload_position(3), payload_velocity(3)]
```

PD plus a filtered L1-style matched-disturbance estimate controls `l_ddot`. PPO
requests `[z_x, z_y, tau / payload_mass]`. Before integration, a batched
relative-degree-two CBF projects `z` so that the actual cable coordinate targets
`||r|| < 0.65`; `0.70` is an independent hard termination limit. The projected
command also satisfies `||z|| <= 8 s^-2`.

From this directory:

```bash
env -u PYTHONPATH ../../../.venv/bin/python train.py \
  --device cpu --num_envs 1024 --iterations 600

env -u PYTHONPATH ../../../.venv/bin/python play.py \
  --device cpu --log_dir train_out/simplified_slung

env -u PYTHONPATH ../../../.venv/bin/python plot_circle.py \
  --device cpu --log_dir train_out/simplified_slung \
  --out circle_rollout.png

# Zero-shot level-drone tilted figure-eight
env -u PYTHONPATH ../../../.venv/bin/python play.py \
  --device cpu --trajectory tilted_figure8 \
  --log_dir ../../../train_out/simplified_slung_first

env -u PYTHONPATH ../../../.venv/bin/python plot_circle.py \
  --device cpu --trajectory tilted_figure8 \
  --log_dir ../../../train_out/simplified_slung_first \
  --out ../../../train_out/simplified_slung_first/tilted_figure8_level_drone_rollout.png
```

Use `--device cuda:0 --num_envs 4096` on a CUDA host.

## Full system without effective control

The next-complexity environment applies PPO residuals to the physical normalized
inputs `[f_L/m_q (3), tau/m_p]`. Residuals are centered on the nonzero hover
equilibrium and bounded to 35% horizontal lift, 25% vertical lift, and 30%
tension. The length PD+L1 loop supplies nominal radial stabilization. Train and
plot it with:

```bash
env -u PYTHONPATH ../../../.venv/bin/python train_full.py \
  --device cpu --num_envs 1024 --iterations 600

env -u PYTHONPATH ../../../.venv/bin/python plot_circle.py --full \
  --device cpu --log_dir train_out/full_slung \
  --out full_circle_rollout.png

# Zero-shot evaluation on a Gerono figure-eight tilted 25 degrees
env -u PYTHONPATH ../../../.venv/bin/python play_full.py \
  --trajectory tilted_figure8 --log_dir train_out/full_slung

env -u PYTHONPATH ../../../.venv/bin/python plot_circle.py --full \
  --trajectory tilted_figure8 --log_dir train_out/full_slung \
  --out tilted_figure8_rollout.png
```

For the tilted figure-eight, the cable reference reels against the payload's
vertical motion and its dynamically feasible cable angle. With
`n* = (x_p_ddot* + g e3) / ||x_p_ddot* + g e3||`, the schedule
`l* = (altitude + l_nominal - z_p*) / n_z*` keeps the drone reference at the
constant altitude `altitude + l_nominal`.

## Multi-drone MUAV analytical branch

`muav_dynamics.py` and `muav_env.py` add a separate analytical PPO prototype
for the fixed-length three-drone payload-attitude model used in
`/home/fsc-jupiter/Source/SciTech-2027-CCM`. This branch intentionally mirrors
the CCM setup's parameters and default circular payload trajectory:

- `m_p = 1.0 kg`
- `J = diag(0.6, 0.6, 0.8) kg m^2`
- three equal drones with `m_i = 1.5 kg`
- equilateral payload anchor layout with `t_x = 1.0 m`
- fixed cable lengths `l_i = 0.9 m`
- default reference `planner_MUAV.circular_trajectory_generator`
  with `r_c = 1.5 m`, `omega_c = 0.2 rad/s`, and identity payload attitude

PPO now acts as the direct controller, just like the simplified single-drone
case. It commands the full reduced-input vector
`[z_1, z_2, z_3, tau_1, tau_2, tau_3]` directly; the CCM reference is used only
to generate trajectory targets and tracking observations. The commands below
reproduce this failed research branch; they are not the recommended controller
workflow:

```bash
env -u PYTHONPATH ../../../.venv/bin/python train_muav.py \
  --device cpu --num_envs 512 --iterations 600 --trajectory circular \
  --log_dir ../../../train_out/muav_slung_pureppo

env -u PYTHONPATH ../../../.venv/bin/python play_muav.py \
  --device cpu --trajectory circular \
  --log_dir ../../../train_out/muav_slung_pureppo
```

The analytical CCM reference is used only as a trajectory generator. There is
no baseline controller in this direct-control MUAV environment. The completed
run and all tuning probes eventually collapsed to zero survival, so this branch
is retained as a failed research comparison and has no approved checkpoint.

`train_muav.py` now exposes the main tuning knobs directly on the CLI:
`--actor_hidden_dims`, `--critic_hidden_dims`, `--init_std`,
`--learning_rate`, `--clip_param`, `--desired_kl`,
`--num_learning_epochs`, `--num_mini_batches`, and `--steps`.

Important caveat: this is the SciTech CCM repo's reduced MUAV plant, so cable
lengths are fixed in this first PPO branch. It is not yet the variable-length
multi-drone system from the full support derivation.

## Current multi-UAV controller

Use the nominal geometric tracking controller in
`geometric_residual_ppo/paper_sim/controller.py`. It is the required analytical
multi-UAV controller and the zero-action baseline for the residual experiments.

Do not use a residual-PPO checkpoint as the controller. Both completed
three-seed residual designs failed the paired acceptance gate: position was
roughly flat to improved, but payload attitude was worse on every seed and the
attitude win rate was `0%`. The attitude-weighted redesign reduced the
regression to `22-37%`, but still failed. See
`geometric_residual_ppo/TESTING_PLAN.md` for the fixed gate and complete result.

A separate experiment uses PPO only to gate filtered measured `d_j`
compensation. It keeps the geometric tracking law intact and caps compensation
at 50%. Three independent 600k-step runs all passed 50 paired unseen 50-second
evaluations with zero failures and improvements in position, attitude, and
cable-length metrics. This is the accepted analytical disturbance
augmentation; the nominal geometric controller remains the controller and
minimum-action fallback. A causal velocity-only UDE candidate now replaces
direct `d_j` access with delayed/noisy payload and cable kinematics while
retaining the same bounded gate. Its full three-seed validation also passed:
zero terminations across 50 paired 50-second episodes per seed, position
improvements of `0.229-0.263%`, attitude improvements of `13.58-15.86%`, and
cable improvements of `17.84-20.49%`. The estimator-based gate is accepted for
the analytical synthetic-sensor model; neither result is yet validated in
Isaac/PhysX or hardware.

The next non-reduced lift/attitude realization is stable only through 2%
payload parameter uncertainty on the current hard-seed check; 5-10% causes
the geometric fallback itself to leave the recovered-thrust safe cone. A
zero-shot control-affine policy and the first physical-specific PPO both remain
safe at 2% but trade better position for worse attitude and cable metrics. A
second probe separated transverse and parallel `d_j` gates; it learned to turn
compensation almost entirely off and did not pass the paired gate. No long
physical PPO run is approved. The next problem is stabilizing the geometric
realization over the original 10% payload mass/inertia distribution before
retesting compensation. This is an intermediate analytical fidelity gate, not
Isaac/PhysX validation.
