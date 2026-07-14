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
