# X650 variable-length slung-load PPO

This is the first Isaac/PhysX version of the variable-cable experiment. PhysX
integrates the X650, two rigid cable rods, prismatic winch, and payload. PPO sees
41 values and commands only the four normalized rotor throttles. A separate
PD + filtered L1-style controller commands prismatic-joint retracting force.

The X650 motor uses the experimental Pegasus calibration directly:

- exact first-order rotor-speed lag at every 250 Hz physics substep;
- `lambda = 10.51 1/s`, armed idle `81.8374 rad/s`, maximum
  `817.5911 rad/s`;
- quadratic thrust coefficient `4.536223e-5 N/(rad/s)^2`;
- steady propeller yaw torque ratio `kq/kf = 0.0184426559`.

The authored X650 propeller revolute joints are animated from the same lagged
rotor state, capped at `100 rad/s` for visualization and counter-rotating with
the Pegasus `rot_dir` convention. This visual cap does not replace or bypass the
full identified rotor speed used by the thrust model.

The policy/controller rate is 125 Hz. Episodes terminate at `||r|| >= 0.7`,
and the reward adds a steep soft penalty beyond `||r|| = 0.5`. This is a learned
safety constraint, not a formal runtime guarantee; a future safety-filter stage
is still needed before hardware use. Cable length is physically constrained to
`[0.6, 1.4] m` by the prismatic joint, with a steep reward penalty near either
hard stop. Hard-stop contact alone does not terminate an episode.

From the repository root, first run the small PhysX smoke test:

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/smoke.py \
  --headless --device cuda:0
```

Then launch the first circle training run:

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/train.py \
  --headless --device cuda:0 --num_envs 1024 --iterations 1500
```

Evaluate a checkpoint and generate the circle report with:

```bash
MPLCONFIGDIR=/tmp/matplotlib env -u PYTHONPATH \
  OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/evaluate.py \
  train_out/x650_variable_slung_circle_v4_upright_continue/model_598.pt \
  --headless --device cuda:0 --num_envs 64 --steps 1500 \
  --plot \
  train_out/x650_variable_slung_circle_v4_upright_continue/circle_rollout.png
```

Show the trained policy flying 16 high-fidelity X650 payload rigs in parallel in
the live RTX viewport with:

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/evaluate.py \
  train_out/x650_variable_slung_circle_v4_upright_continue/model_598.pt \
  --device cuda:0 --num_envs 16 --steps 10000 --trajectory circle
```

The window opens on an automatically framed grid and draws the orange payload
reference in every environment. This is the same batched PhysX plant and policy
used for evaluation, including the authored X650, moving propellers, two rigid
cable rods, active prismatic winch, and payload. Keep the showcase batch modest
(about 9--25 environments); use the 1024-environment headless command above for
PPO training. A viewport recording therefore demonstrates the parallel policy
rollout honestly, while the training claim should be captioned separately as
"PPO trained with 1024 parallel environments."

Use `--trajectory tilted_figure8` for the level-drone figure-eight reference.
Checkpoints default to `train_out/x650_variable_slung_circle/`. The external X650
USD remains owned by the Pegasus checkout and is not modified; set
`ISAACFLIGHT_X650_USD` if it is stored elsewhere.
