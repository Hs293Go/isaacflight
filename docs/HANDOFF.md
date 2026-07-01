# isaacflight — session handoff

Context to resume work. Durable directives live in `CLAUDE.md`; this is the narrative,
the decisions + their rationale, and what's next. (Commit hashes are omitted — history is
curated/squashed in parallel; trust the code state.)

## Status snapshot

A torch-native, Isaac-Lab-first framework kernel that **boots and flies**:

- **Kernel** (torch-only, imports without the sim): `State` + frames, the `Vehicle` /
  `Sensor` / `Backend` / `Task` / `Runner` ABCs, `Actuation`, `QuadrotorPlant`,
  `PDController`, `HoverTask`, and the math libs `conversions` + `so3`.
- **Lab** (isaaclab impls): `ArticulationVehicle`, `LabVectorizedEnv` (kernel composed into
  a `DirectRLEnv`).
- **Examples**: `pd_hover` (PD geometric controller flying one racer — **verified live**:
  climbs to hover, holds, tracks a lateral setpoint step), `smoke` (vehicle bridge),
  `smoke_runner` (the RL env construct+step on `cuda:0`).
- **Tests**: 33 pass (`test_kernel` incl. the Isaac-free import boundary, `test_conversions`,
  `test_so3` — 14, scipy oracle). Whole package ruff-clean.

Verified live (headless boots): vehicle bridge (hover holds vs zero-thrust falls, NED frames
correct), 16-env runner (finite obs/reward, hover beats random), and the PD hover
(`held=True, tracked=True`, ~0.045 m steady height overshoot, blue IDR-style scene).

## What was built this session

1. **The Isaac Lab layer** — `ArticulationVehicle` (batched `State` read via the tensor API +
   rotor-wrench / joint apply; `read_state` is pure and clones velocities so a snapshotted
   `State` can't mutate across steps; `commit_step` latches v for the accel finite-diff),
   `LabVectorizedEnv` (kernel→DirectRLEnv), `QuadrotorPlant` (allocation) + `allocate`
   (inverse mixer), `HoverTask`, `Task.pre_step`. Added isaacsim+isaaclab to the `isaaclab`
   group.
2. **`so3.py`** — faithful, batch-aware, branchless port of `rotation.hpp`. After review, the
   `matrix_to_quat` was rewritten to the canonical **Shoemake/Ceres** form (`trace>=0` branch
   + cyclic diagonal branch). `test_so3.py` slims the C++ TYPED 1000-trial suite to batched
   float64 with scipy as the oracle.
3. **`PDController` rebuilt on `so3` + inertia-aware** — `so3.quat_to_matrix`/`so3.vee`
   replaced the inline hacks; the attitude loop commands angular accel→torque via the body
   inertia (+ gyroscopic), fixing the light-racer NaN. The example reads the racer inertia
   from the articulation and passes it.
4. **`examples/` subpackage** — moved the runnable demos out of `lab/`; `_scene.py` adds
   IDR-style lighting (cool dome + tilted key) and the blue grid (`GroundPlaneCfg(color=None)`
   — the default `(0,0,0)` was overpainting the USD's native blue). Examples print flushed
   live progress.

## Decisions + rationale

- **vmap vs a rotation lib:** chose the lib. `so3` gives the controller a clean
  `quat_to_matrix`/`vee` and the better Ceres SO(3) log without vmap's tracing/debugging tax,
  and reads like the reference for auditing against quadsim/Ceres.
- **Euler convention (resolved, no fix needed):** `conversions.*` and `so3.*` euler are the
  **same** convention — verified to 2e-16. scipy extrinsic-`'xyz'` ≡ intrinsic-ZYX (aerospace
  yaw-pitch-roll). The quat/matrix is **active body→world** (`v_world = R·v_body`); equals the
  transpose of the passive world→body ZYX DCM. Only optional dedup remains (point
  `conversions` euler at `so3`) — left undone because `test_conversions.py` covers the current
  ones.
- **Inertia-aware controller:** raw torque gains are airframe-specific (iris gains NaN'd the
  0.47 kg racer). Commanding angular acceleration makes the gains frequencies, portable.
- **`print(flush=True)` works** under AppLauncher (A/B tested vs `carb.log_warn`, which only
  hits the kit log). The examples use it.
- **examples/ move:** `lab/` is contract impls; runnable demos belong in a separate namespace
  (matches quadsim, keeps the import direction one-way).

## Next steps (roughly prioritized)

1. **Wire real RL training** — `rsl_rl` / `skrl` over `LabVectorizedEnv` (the pieces exist;
   IDR's `isaacracelab/train.py` is the template). Train the `HoverTask`, then rebase IDR's
   racing course as the first real `Task`.
2. **Migrate off the deprecated API** — Isaac Lab warns `set_external_force_and_torque` →
   `permanent_wrench_composer.set_forces_and_torques`; update `ArticulationVehicle`.
3. **The SITL half** — make `LockstepRunner` concrete (PX4/ArduPilot over MAVLink, the
   blocking backend), rebasing quadsim's backends onto the kernel `Backend`. **Timeout-aware:
   PX4 lockstep can hang.**
4. **Aerial manipulator** — the articulated case (base + rotor links + arm joints): the
   `Actuation.joint_effort`/`joint_position` channels + a manipulation `Task`. This is the
   niche/moat (a floating-base Articulation; rigid-free-flyer RL incumbents don't target it).
5. **Vendor an asset** — the examples borrow IDR's `racer.usd` via `parents[4]`; ship an
   isaacflight-native free-flyer (and gates) to cut the IDR dependency.
6. **Optional polish** — `conversions`→`so3` euler dedup; nudge dome/key/gain knobs to match
   IDR's demo.gif more closely.

## Known issues / caveats

- **First boot is slow** (shader warmup) and `sim_app.close()` can hang — verify headless via
  background boot + poll the result file.
- Lighting/visuals can only be confirmed in a **windowed** run (headless has no render).
- The PD hover's ~0.045 m height overshoot is integrator-convergence-limited at 400 steps —
  stable, within tolerance, not chased further.
- The kernel's `runners.py` `VectorizedRunner` ABC is documentation-shaped; the concrete
  `LabVectorizedEnv` *realizes the role* as a `DirectRLEnv` rather than subclassing it
  (DirectRLEnv already owns batched stepping).
