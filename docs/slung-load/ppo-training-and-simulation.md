# Slung-load PPO training, evaluation, and backup

This guide is the operational entry point for every slung-load PPO experiment
currently in this repository. Run commands from the repository root unless a
section explicitly says otherwise.

## The four PPO systems

| System | Plant | Cable | PPO action | Main entry point |
| --- | --- | --- | --- | --- |
| Fixed-length payload tracking | Isaac/PhysX | Passive fixed length | Four rotor commands | `isaacflight-train task=payload_track` |
| Simplified variable length | Analytical torch prototype | PD + filtered L1, analytical | Three effective inputs | `simplified_slung/train.py` |
| Full variable length | Analytical torch prototype | PD + filtered L1, analytical | Hover-centered lift/tension residuals | `simplified_slung/train_full.py` |
| X650 variable length | Isaac/PhysX, experimental motor lag | PD + filtered L1, prismatic winch | Four hover-centered rotor residuals | `x650_variable_slung/train.py` |

The analytical systems are staged research plants and stay under
`getting-started/rl/simplified_slung/`. The fixed-length and X650 systems use
PhysX for ground-truth integration.

The separate analytical multi-UAV experiments under
`simplified_slung/geometric_residual_ppo/` do not add an approved PPO system to
this table. The current multi-UAV controller is the nominal geometric tracking
controller. Both completed three-seed residual-PPO protocols failed their
paired acceptance gate because payload attitude was worse on every seed; do not
deploy or present those residual checkpoints as validated controllers.

The newer measured-`d_j` design keeps that geometric controller intact and lets
PPO gate only filtered, rate-limited disturbance compensation capped at 50%.
All three independent 600k-step runs passed 50 paired unseen 50-second
episodes: zero safety terminations, position RMS `0.24-0.27%` lower, attitude
error `13.8-16.6%` lower, and cable-length RMS `17.5-19.9%` lower. This validates
the augmentation only in the analytical plant; it is not an Isaac/PhysX or
hardware result. Reproduction commands and metrics are in
`simplified_slung/geometric_residual_ppo/README.md`.

A causal velocity-only UDE candidate now estimates `d_j` from 40 ms delayed,
noisy payload/cable kinematics with 2% dropout and feeds it through the same
bounded gate. Its 16,384-step probe passed five paired 50-second episodes with
zero terminations and changed position, attitude, and cable-length error by
`-0.349%`, `-18.12%`, and `-22.22%`. The full seeds `17/29/43` validation then
passed all 50-paired-episode gates with zero terminations: position improved
`0.229-0.263%`, attitude `13.58-15.86%`, and cable length `17.84-20.49%`.
Artifacts are under `train_out/dj_ude_gated_ppo_validation_seed<seed>/`, with
the aggregate verdict in `train_out/dj_ude_gated_ppo_validation_summary.md`.
This accepts the estimator-based bounded gate only for the analytical
synthetic-sensor model, not Isaac/PhysX, flight-computer timing, or hardware.

The next `ude-physical` research gate reconnects recovered per-UAV lift and
SO(3) attitude dynamics. Its nominal orbit is stable, but two hard seeds
survive only through 2% payload uncertainty and fail from 5% upward. The
accepted control-affine policy is safe zero-shot at 2% but fails the
performance gate (`-1.484%` position, `+0.185%` attitude, `+6.497%` cable).
The first 2%-uncertainty physical-specific probe also failed: position improved
`2.763%`, but attitude and cable RMSE worsened `0.514%` and `7.753%`. A second
probe split transverse and parallel `d_j` gates and learned to opt out (mean
gate `4.12e-5`), producing no meaningful improvement and failing the paired
win-rate gate. Artifacts are under `train_out/dj_ude_physical_ppo_probe1/` and
`train_out/dj_ude_physical_channels_ppo_probe1/`. Do not run a long physical
PPO until the geometric fallback is robust over the original 10% payload
mass/inertia distribution. This remains analytical, not Isaac/PhysX evidence.

## Common setup

The validated stack is Python 3.11, Isaac Sim 5.1, and Isaac Lab 2.3.2 on a
Linux computer with an NVIDIA RTX GPU. Install the complete environment once:

```bash
cd /path/to/isaacflight
env -u PYTHONPATH UV_HTTP_TIMEOUT=1000 uv sync --group isaaclab
env -u PYTHONPATH .venv/bin/pytest -q
```

Always remove `PYTHONPATH`; a sourced ROS environment otherwise injects
incompatible Python packages. Isaac commands also need EULA acceptance:

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES .venv/bin/python ...
```

Training outputs go under `train_out/`, which is intentionally gitignored.
Source code in Git and checkpoints in an artifact store are separate parts of a
reproducible run.

## 1. Fixed-length PhysX payload tracking

This is the production-framework PPO baseline. Isaac composes a passive cable
and payload onto the standard airframe at runtime. The payload tracks a circular
reference, and training can randomize steady wind and gusts.

### Train

The published recipe trains over calm-to-6 m/s wind and up to 1.5 m/s gusts:

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES \
  uv run --group isaaclab isaacflight-train \
  --device cuda:0 \
  task=payload_track \
  run_name=payload \
  env.num_envs=4096 \
  env.episode_length_s=12 \
  env.wind_speed_hi=6.0 \
  env.wind_gust_hi=1.5 \
  agent.max_iterations=1500 \
  agent.obs_normalization=true
```

The trainer writes these files to `train_out/payload/`:

- `model_<iteration>.pt`: policy, optimizer, and observation-normalization state;
- `run_cfg.yaml`: exact task and environment configuration recalled by evaluation;
- `events.out.tfevents.*`: optional TensorBoard training history;
- `git/isaacflight.diff`: source provenance captured by the runner.

Resume a run with the same `run_name`:

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES \
  uv run --group isaaclab isaacflight-train \
  --device cuda:0 \
  task=payload_track run_name=payload \
  agent.max_iterations=300 \
  agent.resume=train_out/payload/model_<iteration>.pt
```

### Evaluate headlessly

This scores the same calm, wind, and gust table as the classical baseline:

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES \
  uv run --group isaaclab python -u -m \
  isaacflight.examples.slung_eval \
  run_name=payload --headless --seeds 3 --laps 2
```

### Watch in Isaac Sim

Omit `--headless`. With one seed, the window shows six rigs, one per wind
condition:

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES \
  uv run --group isaaclab python -u -m \
  isaacflight.examples.slung_eval \
  run_name=payload --seeds 1 --laps 2
```

To save a post-processed animation, add `--dump` and run the shared renderer:

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES \
  uv run --group isaaclab python -u -m \
  isaacflight.examples.slung_eval \
  run_name=payload --headless --seeds 1 --dump train_out/payload/slung.npz

env -u PYTHONPATH uv run python scripts/viz_slung.py \
  train_out/payload/slung.npz train_out/payload/slung.gif
```

There is no `train_out/payload/` checkpoint in the current checkout. Train this
system or restore its complete run directory before using `slung_eval`.

## 2. Simplified analytical variable-length system

This torch-batched research system uses the simplified effective inputs from the
JGCD support derivation. PPO requests `[z_x, z_y, tau/m_p]`; a separate PD plus
filtered L1 loop controls cable length, and a CBF projects the transverse input.
It does not boot Isaac Sim.

### Train the circle policy

```bash
env -u PYTHONPATH .venv/bin/python -u \
  getting-started/rl/simplified_slung/train.py \
  --device cuda:0 --num_envs 4096 --iterations 600 \
  --log_dir train_out/simplified_slung_run
```

Resume into a new directory so the original run remains intact:

```bash
env -u PYTHONPATH .venv/bin/python -u \
  getting-started/rl/simplified_slung/train.py \
  --device cuda:0 --num_envs 4096 --iterations 300 \
  --resume train_out/simplified_slung_run/model_<iteration>.pt \
  --log_dir train_out/simplified_slung_run_continue
```

Use `--device cpu --num_envs 1024` when CUDA is unavailable. The current training
entry point trains the circle; the tilted figure-eight option is evaluation-only
for this simplified stage.

### Evaluate

```bash
env -u PYTHONPATH .venv/bin/python -u \
  getting-started/rl/simplified_slung/play.py \
  --device cuda:0 --num_envs 1024 \
  --checkpoint train_out/simplified_slung_run/model_<iteration>.pt \
  --trajectory circle
```

Zero-shot tilted figure-eight evaluation:

```bash
env -u PYTHONPATH .venv/bin/python -u \
  getting-started/rl/simplified_slung/play.py \
  --device cuda:0 --num_envs 1024 \
  --checkpoint train_out/simplified_slung_run/model_<iteration>.pt \
  --trajectory tilted_figure8
```

### Generate a plot

```bash
MPLCONFIGDIR=/tmp/matplotlib env -u PYTHONPATH \
  .venv/bin/python -u \
  getting-started/rl/simplified_slung/plot_circle.py \
  --device cuda:0 \
  --checkpoint train_out/simplified_slung_run/model_<iteration>.pt \
  --trajectory circle --laps 2 \
  --out train_out/simplified_slung_run/circle_rollout.png
```

Current validated artifact:

```text
train_out/simplified_slung_first/model_308.pt
```

Its trained-circle evaluation reported approximately `0.0321 m` payload RMS,
maximum `||r|| = 0.158`, and 100% survival.

## 3. Full analytical variable-length system

This next stage evaluates the full physical-input equations. PPO outputs bounded
lift and tension residuals around the nonzero loaded-hover equilibrium. The
separate length loop remains PD plus filtered L1.

### Train the circle policy

```bash
env -u PYTHONPATH .venv/bin/python -u \
  getting-started/rl/simplified_slung/train_full.py \
  --device cuda:0 --num_envs 4096 --iterations 600 \
  --trajectory circle --log_dir train_out/full_slung_run
```

### Evaluate

```bash
env -u PYTHONPATH .venv/bin/python -u \
  getting-started/rl/simplified_slung/play_full.py \
  --device cuda:0 --num_envs 1024 \
  --checkpoint train_out/full_slung_run/model_<iteration>.pt \
  --trajectory circle
```

### Generate a plot

```bash
MPLCONFIGDIR=/tmp/matplotlib env -u PYTHONPATH \
  .venv/bin/python -u \
  getting-started/rl/simplified_slung/plot_circle.py --full \
  --device cuda:0 \
  --checkpoint train_out/full_slung_run/model_<iteration>.pt \
  --trajectory circle --laps 2 \
  --out train_out/full_slung_run/full_circle_rollout.png
```

### Tilted figure-eight

Evaluate a circle policy zero-shot:

```bash
env -u PYTHONPATH .venv/bin/python -u \
  getting-started/rl/simplified_slung/play_full.py \
  --device cuda:0 --num_envs 1024 \
  --checkpoint train_out/full_slung_run/model_<iteration>.pt \
  --trajectory tilted_figure8
```

Fine-tune from the circle policy:

```bash
env -u PYTHONPATH .venv/bin/python -u \
  getting-started/rl/simplified_slung/train_full.py \
  --device cuda:0 --num_envs 4096 --iterations 300 \
  --trajectory tilted_figure8 \
  --resume train_out/full_slung_run/model_<iteration>.pt \
  --log_dir train_out/full_slung_figure8
```

Current validated artifact:

```text
train_out/full_slung_first/model_656.pt
```

Its trained-circle evaluation reported `0.0297 m` payload RMS, maximum
`||r|| = 0.1838`, and 100% survival. The existing figure-eight result is
zero-shot and must not be presented as figure-eight-trained performance.

## 4. Upright X650 variable-length PhysX system

This is the highest-fidelity current model. It loads the X650 USD from the
separate `fsc_PegasusSimulator` checkout, composes the two-rod cable, prismatic
winch, and payload in memory, and uses the experimental thrust curve and
first-order motor lag. PPO commands four rotor residuals around loaded hover;
the cable length uses its separate PD plus filtered L1 controller.

### Supply the external X650 USD

The default path is specific to the development computer. On every other
computer, set an absolute path:

```bash
export ISAACFLIGHT_X650_USD=/absolute/path/to/x650.usd
```

The source asset in the current Pegasus checkout is:

```text
extensions/fsc_aerial_manipulation/fsc_aerial_manipulation/
rotorcraft/assets/x650.usd
```

IsaacFlight does not modify this USD and does not save a new composed USD.

### Smoke-test the plant

Always run this before training on a new computer:

```bash
env -u PYTHONPATH \
  OMNI_KIT_ACCEPT_EULA=YES \
  ISAACFLIGHT_X650_USD="$ISAACFLIGHT_X650_USD" \
  .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/smoke.py \
  --headless --device cuda:0 --num_envs 1 --steps 100 --hover
```

The corrected plant must reset upright, keep finite state, and show rotor joint
velocities near `+/-100 rad/s`. That cap is visual only; thrust uses the full
lagged experimental rotor speed.

### Train from scratch

```bash
env -u PYTHONPATH \
  OMNI_KIT_ACCEPT_EULA=YES \
  ISAACFLIGHT_X650_USD="$ISAACFLIGHT_X650_USD" \
  .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/train.py \
  --headless --device cuda:0 \
  --num_envs 256 --iterations 600 --trajectory circle \
  --log_dir train_out/x650_variable_slung_upright
```

Increase `--num_envs` when GPU memory allows. The validated RTX 3080 run used
256 environments.

Resume training:

```bash
env -u PYTHONPATH \
  OMNI_KIT_ACCEPT_EULA=YES \
  ISAACFLIGHT_X650_USD="$ISAACFLIGHT_X650_USD" \
  .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/train.py \
  --headless --device cuda:0 --num_envs 256 --iterations 300 \
  --trajectory circle \
  --resume train_out/x650_variable_slung_upright/model_<iteration>.pt \
  --log_dir train_out/x650_variable_slung_upright_continue
```

### Evaluate headlessly and save a plot

```bash
MPLCONFIGDIR=/tmp/matplotlib env -u PYTHONPATH \
  OMNI_KIT_ACCEPT_EULA=YES \
  ISAACFLIGHT_X650_USD="$ISAACFLIGHT_X650_USD" \
  .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/evaluate.py \
  train_out/x650_variable_slung_upright/model_<iteration>.pt \
  --headless --device cuda:0 --num_envs 64 --steps 1500 \
  --trajectory circle \
  --plot train_out/x650_variable_slung_upright/circle_rollout.png
```

### Watch in Isaac Sim

Omit `--headless` and keep one environment:

```bash
env -u PYTHONPATH \
  OMNI_KIT_ACCEPT_EULA=YES \
  ISAACFLIGHT_X650_USD="$ISAACFLIGHT_X650_USD" \
  .venv/bin/python -u \
  getting-started/rl/x650_variable_slung/evaluate.py \
  train_out/x650_variable_slung_circle_v4_upright_continue/model_598.pt \
  --device cuda:0 --num_envs 1 --steps 10000 --trajectory circle
```

Use `--trajectory tilted_figure8` for zero-shot evaluation. To train or fine-tune
that trajectory, pass the same option to `train.py` and use a new log directory.

The only current valid upright X650 checkpoint is:

```text
train_out/x650_variable_slung_circle_v4_upright_continue/model_598.pt
```

The 64-environment evaluation produced 100% survival, `0.077 m` payload RMS,
maximum `||r|| = 0.103`, cable range `[0.750, 1.250] m`, and zero ground,
divergence, or cable-angle failures. Do not use any X650 checkpoint through v3;
those runs used an invalid inverted body/thrust-frame configuration.

## Google Drive archive manifest

Git should remain the source-code authority. Google Drive should store generated
models, external research assets, and enough provenance to reconstruct the exact
run. Use a folder such as:

```text
IsaacFlight-SlungLoad/
├── checkpoints/
├── plots/
├── assets/
├── derivation/
└── provenance/
```

### Exact folder mapping

Use one subdirectory per run under both `checkpoints/` and `plots/`. The folder
name must match the original directory under `train_out/`:

```text
checkpoints/
├── simplified_slung_first/
│   ├── model_308.pt
│   └── events.out.tfevents.*
├── full_slung_first/
│   ├── model_656.pt
│   └── events.out.tfevents.*
├── x650_variable_slung_circle_v4_upright/
│   └── model_299.pt
├── x650_variable_slung_circle_v4_upright_continue/
│   └── model_598.pt
└── payload/                         # after fixed-length training
    ├── model_<final>.pt
    └── run_cfg.yaml                 # required by slung_eval

plots/
├── simplified_slung_first/
│   ├── circle_rollout.png
│   └── tilted_figure8_level_drone_rollout.png
├── full_slung_first/
│   ├── full_circle_rollout.png
│   └── tilted_figure8_level_drone_rollout.png
├── x650_variable_slung_circle_v4_upright_continue/
│   └── circle_rollout.png
└── payload/                         # when generated
    ├── slung.npz
    └── slung.gif
```

The five top-level folders mean:

| Google Drive folder | Put these files here |
| --- | --- |
| `checkpoints/` | PPO weights (`model_*.pt`), `run_cfg.yaml`, and optional TensorBoard `events.out.tfevents.*` files |
| `plots/` | Evaluation figures (`*.png`), animations (`*.gif`), and saved rollout data (`*.npz`) |
| `assets/` | `x650.usd`, the propeller test report, and any other external vehicle or motor-identification data |
| `derivation/` | `support_document.tex`, its PDF, `main.tex`, `literature.bib`, and related mathematical derivation material |
| `provenance/` | Git bundles, commit IDs, `isaacflight.diff`, Python package list, GPU report, and checksums |

To restore a run, copy both matching subdirectories back into the same local run
directory. For example, restore
`checkpoints/x650_variable_slung_circle_v4_upright_continue/*` and
`plots/x650_variable_slung_circle_v4_upright_continue/*` into
`train_out/x650_variable_slung_circle_v4_upright_continue/`. The analytical and
X650 scripts can also load a `.pt` from any explicitly supplied path. The
fixed-length `slung_eval` is stricter: keep `model_*.pt` and `run_cfg.yaml`
together under `train_out/payload/`.

### Essential files to upload now

Upload these valid model artifacts:

```text
train_out/simplified_slung_first/model_308.pt
train_out/full_slung_first/model_656.pt
train_out/x650_variable_slung_circle_v4_upright/model_299.pt
train_out/x650_variable_slung_circle_v4_upright_continue/model_598.pt
```

`model_598.pt` is sufficient for running the final X650 policy. Preserve
`model_299.pt` as the boundary between the initial and resumed training stages.

Upload the corresponding result plots:

```text
train_out/simplified_slung_first/circle_rollout.png
train_out/simplified_slung_first/tilted_figure8_level_drone_rollout.png
train_out/full_slung_first/full_circle_rollout.png
train_out/full_slung_first/tilted_figure8_level_drone_rollout.png
train_out/x650_variable_slung_circle_v4_upright_continue/circle_rollout.png
```

Upload the external X650 and motor-identification assets if the Pegasus Git
remote is not guaranteed to remain available:

```text
fsc_PegasusSimulator/.../rotorcraft/assets/x650.usd
fsc_PegasusSimulator/docs/propeller_testing/MN_4014_15x5_report.pdf
```

Also archive the derivation sources:

```text
JGCD-paper-longhao/support_document.tex
JGCD-paper-longhao/build/support_document.pdf
JGCD-paper-longhao/main.tex
JGCD-paper-longhao/literature.bib
```

After training the fixed-length PhysX policy, upload its entire compact run
directory because `slung_eval` relies on the configuration sidecar:

```text
train_out/payload/model_<final>.pt
train_out/payload/run_cfg.yaml
train_out/payload/slung.npz       # if generated
train_out/payload/slung.gif       # if generated
```

There is no fixed-length `train_out/payload/` checkpoint in this checkout yet.

### Recommended complete research archive

For the analytical runs, upload the complete valid directories if space allows:

```text
train_out/simplified_slung_first/
train_out/full_slung_first/
```

For the upright X650, upload both valid training stages:

```text
train_out/x650_variable_slung_circle_v4_upright/
train_out/x650_variable_slung_circle_v4_upright_continue/
```

These folders include intermediate checkpoints, TensorBoard events, plots, and
the captured Git diff. The entire current `train_out/` tree is about 75 MB, but
it also contains invalid X650 shakedown, v1, v2, and v3 policies. Prefer the
curated valid directories above, or label the invalid folders clearly if they
are retained for historical debugging.

Create a Git bundle after committing and pushing the source changes. This gives
Drive an independent, complete repository backup without copying `.git` by hand:

```bash
git bundle create isaacflight-all.bundle --all
git -C /path/to/fsc_PegasusSimulator bundle create fsc-Pegasus-all.bundle --all
git -C /path/to/JGCD-paper-longhao bundle create JGCD-paper-all.bundle --all
```

Upload the three bundles under `provenance/`. Record the exact revisions and
machine environment there as well:

```bash
git rev-parse HEAD > provenance/isaacflight_commit.txt
git -C /path/to/fsc_PegasusSimulator rev-parse HEAD \
  > provenance/fsc_pegasus_commit.txt
git -C /path/to/JGCD-paper-longhao rev-parse HEAD \
  > provenance/jgcd_paper_commit.txt
env -u PYTHONPATH uv pip freeze > provenance/python_packages.txt
nvidia-smi > provenance/nvidia-smi.txt
```

Finally generate checksums after assembling the Drive folder:

```bash
find IsaacFlight-SlungLoad -type f ! -name SHA256SUMS -print0 | sort -z | \
  xargs -0 sha256sum > IsaacFlight-SlungLoad/SHA256SUMS
```

### Do not upload

Do not copy these reproducible or misleading bulk files to Drive:

- `.venv/` (currently about 17 GB); recreate it with `uv sync --group isaaclab`;
- Isaac Sim shader caches and Kit logs;
- `__pycache__/`, `.pytest_cache/`, `.lsp/`, or build directories;
- `x650.usd.bak_*` unless a specific historical comparison requires them;
- `AM_realign.usda` for this bare-X650 experiment;
- invalid X650 checkpoints through v3, unless stored in a clearly marked
  `invalid_historical/` directory.

## Before moving to another computer

1. Commit and push the source code; uncommitted files are not transferred by
   `git push`.
2. Upload the valid artifact directories and external assets listed above.
3. Generate the Git bundles, revision files, package list, GPU report, and
   checksums.
4. On the new computer, clone Git, run `uv sync --group isaaclab`, restore the
   checkpoint directories, set `ISAACFLIGHT_X650_USD`, and run the X650 smoke
   test before launching evaluation.
