# CLAUDE.md

Working directives for **isaacflight** — a torch-native, Isaac-Lab-first framework KERNEL
for GPU-parallel flight **and** aerial manipulation, distilled from two lineages
(Pegasus Simulator's Vehicle/Sensor/Backend shape + SITL · IDR's GPU-parallel
DirectRLEnv + batch-native tensor API). Read this before editing.

## Nomenclature (chat only, never in code)

- **IDR** — `isaac-drone-racing`, the sibling MWE at `../isaac-drone-racing`. Source of the
  validated racer (`racer.usd`, borrowed by the examples), the parity discipline, and the
  classical-plant wrench allocation `so3`/`plant` reproduce.
- **rotation.hpp** — `~/src/hs293math/include/hs293go/rotation.hpp`, the C++ Eigen rotation
  library `so3.py` is a faithful port of (Ceres exp/log, Shoemake matrix→quat).

## Running anything (read first)

- **Always prefix sim commands with `env -u PYTHONPATH`** — a sourced ROS distro leaks its
  `PYTHONPATH` into the 3.11 venv and breaks even pytest (`ModuleNotFound: lark`).
- **Kernel only** (no sim): `env -u PYTHONPATH uv run pytest -q` — the kernel is torch-only.
- **Full sim** (Isaac Sim 5.1 / Isaac Lab 2.3, cp311) is the opt-in `isaaclab` group:
  `env -u PYTHONPATH uv sync --group isaaclab` (heavy; isaacsim+isaaclab from the nvidia
  index). The group needs **numpy<2** — core numpy/scipy stay unpinned so Sim 5.1 governs.
- **Run an example**:
  `env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab python -m isaacflight.examples.classical_nav [--headless]`
- **Lint**: `ruff check <files>` — ONE ruff: the system binary matches the prek hook's
  pinned rev (v0.15.12, `.pre-commit-config.yaml`; 88 cols, google docstrings, preview),
  so dev lint and the commit gate can never disagree. Keep everything ruff-clean.
- **Type checker is `ty`** (`ty.toml` + `scripts/gen_isaac_lsp.py` for the `.lsp/` overlay,
  rebuilt after each `uv sync`). IDE "could not resolve isaaclab/torch" errors are expected
  noise — the LSP doesn't see the uv venv.

## Sim gotchas (learned the hard way)

- **`print(..., flush=True)` DOES reach the console** under AppLauncher — the "Isaac swallows
  stdout" belief only applies to buffered stdout on a hard exit and to `carb.log_warn`
  (which routes to the kit log, *not* stdout). Examples print flushed progress AND mirror the
  verdict to a result file (`/tmp/isaacflight_*.txt`).
- **Isaac sometimes hangs on `sim_app.close()`** (slow/never-returning shutdown). For
  headless verification, run the boot in the **background** and **poll the result file**
  rather than waiting for a clean exit. First boot is slow (shader warmup); later ones use
  the warm cache.
- **The IDE reformats on save** (ruff format), which races the `Edit` tool ("file modified
  since read"). For multi-edit passes, prefer a one-shot `python` replace script
  (read→replace→write) over sequential `Edit` calls.

## Architecture — preserve these

- **Three layers, one import direction `examples → lab → kernel`:**
  - **kernel** (`isaacflight/*.py`): torch + ABCs, **imports without booting the sim**
    (no `isaaclab` at module load; Isaac types only under `TYPE_CHECKING`). Enforced by
    `tests/test_kernel.py::test_kernel_imports_without_isaac`. Contracts: `State` (+ frames),
    `Vehicle`/`Sensor`/`Backend`/`Task`/`Runner` (ABCs), `Actuation`, the `Quadrotor`
    airframe + pluggable `Motor`, `PDController`, `HoverTask`, `RaceTask`, and the math
    libs `conversions` + `so3`.
    `Task` has `pre_step`/`post_step` lifecycle hooks (latch pre-physics state / cache the
    post-physics transition) so stateful tasks stay order-independent of the env callbacks.
  - **lab** (`isaacflight/lab/`): the concrete isaaclab impls — `ArticulationVehicle`
    (Vehicle over an Articulation tensor view) and `LabVectorizedEnv` (the kernel composed
    into a `DirectRLEnv`). These import isaaclab → need a booted app first.
  - **examples** (`isaacflight/examples/`): runnable demos (`classical_nav`, `smoke`,
    `smoke_runner`, the per-task evals — the packaged trainer is `isaacflight-train`
    (`apps/train.py`), rsl_rl PPO over `LabVectorizedEnv`, configured by
    `_config.py` (OmegaConf `RunCfg`) + `_builders.py`) + `_scene.py` (IDR-style
    lighting/ground). Not imported by the kernel.
- **Batch-native everywhere** (leading `num_envs` dim) from line one.
- **Quaternions are `(x, y, z, w)`** (scipy / Isaac-after-conversion). Isaac articulation
  quats are `(w, x, y, z)` — convert at the boundary.
- **`so3` is THE rotation foundation** — a faithful, batch-aware, **branchless** (per-element
  `torch.where`, vmap-able) port of `rotation.hpp`: Ceres angle-axis↔quat (linear in angle),
  Shoemake `matrix_to_quat` (the Ceres `RotationMatrixToQuaternion` form), Rodrigues, and
  **aerospace ZYX** euler↔quat. `conversions.py` (the IDR frame bridge) and `so3` euler are
  the **same convention** (verified to machine ε: scipy extrinsic-`'xyz'` ≡ intrinsic-ZYX);
  the quat/matrix is the **active body→world** rotation `v_world = R·v_body`.
- **Frames:** ENU-FLU is Isaac-native (what the RL runner reads); NED-FRD is the
  autopilot/SITL boundary. `State` carries ENU-FLU, exposes NED-FRD accessors.
- **The two-runner split:** `VectorizedRunner` (batched, non-blocking RL over `DirectRLEnv`)
  vs `LockstepRunner` (single-env, blocking SITL — the MAVLink hang lives only here). They
  share the Vehicle/State/Sensor/Backend/Actuation data contract. The vectorized case has no
  `Backend` object — the trainer's policy IS the backend, outside the env.
- **`PDController` is inertia-aware**: it commands an angular *acceleration* and converts to
  torque via the body inertia (+ gyroscopic term), so the gains are airframe-independent
  frequencies. Raw torque gains tuned for one craft blow up a lighter one — don't regress
  this. Its inverse mixer (wrench→per-rotor thrust, `_mix3_inv`) is built from the
  airframe geometry.
- **The plant is the allocation only** — rotor command→thrust *motor model* is deliberately
  out of scope (pluggable; adopt Isaac Lab's contrib `Multirotor`/`Thruster`). Dynamics is
  commodity; the moat is the integration + the aerial-manipulator niche.
- **Never ship an analytic simulation plant.** A *simulation plant* integrates rigid-body
  dynamics (F=ma, τ=Iω̇) to advance the vehicle's GROUND-TRUTH state. Shipped code (`src/`,
  `examples/`) advances state ONLY through the GPU-parallel, Isaac-native articulation
  plant — a hand-rolled one competes with the framework's moat. Analytic dynamics is
  permitted ONLY under `tests/` (regression / verification).
  - **Discriminator — which side of the line:** if the output is the next *ground-truth
    state*, it is a plant → banned in shipped code. If the output is an *estimate* (a
    filter) or a *command / allocation* (a controller), it is EXEMPT even when it uses a
    signature below. Exempt modules: `eskf.py`, `control.py` (so the ESKF's nominal-
    quaternion propagation and `PDController`'s inverse mixer are fine).
  - **Grep signatures of a banned plant** (a violation OUTSIDE `tests/` and the exempt
    modules above):
    - `cross(omega, inertia * omega)` — Coriolis / centrifugal via the inertia tensor
    - rotor forces → body wrench by crossing moment arms: `cross(r, F)`, `sum(rx*thrust)`
    - `quat_multiply(q, angle_axis_to_quat(omega * dt))` advancing the TRUE attitude

## SITL / PX4 offboard paths — don't conflate these

Two distinct PX4 OFFBOARD paths coexist; see `AGENTS.md` and
`docs/sitl_integration.md` for the full message flow:

- `isaacflight/examples/sitl_offboard.py` is the built-in MAVLink demo —
  position/body-rate setpoints only, no direct motor control.
- `isaacflight-sitl-launch --agent` runs the passive Isaac↔PX4 HIL plant + the
  Micro XRCE-DDS Agent; an external ROS 2 controller (`apl20_ros/autopilot_node`,
  intentionally outside this repo) publishes PX4 `ActuatorMotors` in OFFBOARD
  mode, gated by PX4's own arm/saturation logic.
- The external-DDS path needs Pegasus HIL **non-lockstep** mode — a DDS
  OFFBOARD transition can pause one PX4 actuator cycle, and synchronous
  lockstep then deadlocks waiting for the reply. Keep lockstep enabled for the
  PX4-owned examples; disable it only for this wall-clock external-controller
  path.

## Research prototypes (analytical, outside the kernel)

`getting-started/rl/` holds staged PPO research confined outside the
kernel/lab/examples layers — never move an analytic plant from here into
shipped code (see the "Never ship an analytic simulation plant" rule below).
Read the directory's own `PROGRESS.md`/`README.md` before changing it:

- `simplified_slung/`: the analytical, torch-batched variable-length
  single-drone slung-load PPO experiment (tracks
  `/home/longhao/source/JGCD-paper-longhao/support_document.tex`).
- `simplified_slung/geometric_residual_ppo/`: a bounded PPO residual on top of
  a nominal multi-UAV (`N=3`) geometric tracking controller for a
  cable-suspended rigid-body payload (`paper_sim` derivation lives in the
  sibling `automatica_simulation` checkout). Zero action recovers the nominal
  controller exactly. The nominal geometric tracking controller is the current
  required controller: both three-seed residual-PPO designs failed the paired
  acceptance gate because they degraded payload attitude, so no residual
  acceleration-residual checkpoint is approved for use. A separate measured-
  `d_j` design lets PPO gate only a filtered, rate-limited compensation term
  capped at 50%, with minimum action recovering the nominal controller. Its
  three independent 600k-step runs all passed the paired 50-episode/50-second
  analytical gate, improving position, attitude, and cable length without a
  safety termination. It is the accepted analytical disturbance augmentation;
  the geometric controller remains the controller and fallback. This is not an
  Isaac/PhysX or hardware validation. A next-fidelity candidate replaces direct
  `d_j` access with a causal velocity-only UDE under 40 ms delay, noisy rate
  channels, and dropouts. Its full three-seed 600k-step validation also passed
  all 50-paired-episode gates with zero terminations and improvements in every
  mean metric. The estimator-based bounded gate is accepted only for the
  analytical synthetic-sensor model; it is not an Isaac/PhysX,
  flight-computer-timing, or hardware result (see `PROGRESS.md` and
  `TESTING_PLAN.md`).
  A following non-reduced analytical gate recovers physical per-UAV lift and
  simulates the SO(3) attitude inner loops. It is nominally stable, but the
  current geometric realization survives the tested hard seeds only through
  2% payload mass/inertia uncertainty; 5-10% remains an explicit robustness
  failure. Two short physical-specific PPO probes at 2% failed the paired
  performance gate: the shared-gate policy traded improved position for worse
  attitude/cable error, and a split transverse/parallel policy learned to opt
  out with an almost-zero gate. Do not run long physical PPO until the
  geometric fallback is robust over the original 10% payload distribution.
  Do not claim this intermediate plant as Isaac/PhysX.
- `x650_variable_slung/`: the first Isaac/PhysX migration of the variable-length
  slung-load system (real X650 USD, PhysX prismatic winch, rsl_rl PPO). See
  `docs/slung-load/ppo-training-and-simulation.md` for the reproduction path and
  valid-checkpoint provenance.

## Code quality

- Match surrounding idiom/comment density. Docstrings on public functions; google style.
- **Axis-insert idiom:** `[..., None]` / `[None, ...]` for the kernel math (numpy/jax-legible,
  matters for the `conversions` numpy twin in IDR); `.unsqueeze(dim)` only where the inserted
  axis is interior and naming it aids reading (the Isaac wrench `set_external_force_and_torque`
  bodies axis).
- **Cite provenance for physical numbers** — racer mass/inertia are read live from the USD;
  arm geometry + κ trace to IDR's `racer_env` (SourceOne CAD).

## How to work

- **Commit only when asked.** End commit messages with the `Co-Authored-By` + `Claude-Session`
  trailers. The user actively curates history (amend/squash in parallel) — describe state, not
  volatile hashes.
- **Measure, don't assume; take a position and push back.** Verify the premise (the
  "convention mismatch" and "Isaac swallows print" were both false on inspection). Flag stale
  numbers and caveats honestly; never cherry-pick the good rollout.
- Be concise and scannable.
