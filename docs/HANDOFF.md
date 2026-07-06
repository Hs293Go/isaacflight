# isaacflight — session handoff

Context to resume work. Durable directives live in `CLAUDE.md`; this is the narrative,
the decisions + their rationale, and what's next. (Commit hashes are omitted — history is
curated/squashed in parallel; trust the code state.)

## Status snapshot

A torch-native, Isaac-Lab-first framework kernel that **boots and flies**:

- **Kernel** (torch-only, imports without the sim): `State` + frames, the `Vehicle` /
  `Sensor` / `Backend` / `Task` / `Runner` ABCs (`Task` now has `pre_step`/`post_step`
  lifecycle hooks), `Actuation`, the `Quadrotor` airframe + `Motor`, `PDController`,
  `HoverTask`, `RaceTask`
  (gate-progress, ported from IDR), and the math libs `conversions` + `so3`.
- **Lab** (isaaclab impls): `ArticulationVehicle`, `LabVectorizedEnv` (kernel composed into
  a `DirectRLEnv`; task-pluggable via `cfg.task` = "hover" | "race", same loop).
- **Examples**: `classical_nav` (PD geometric controller flying one racer — **verified live**:
  climbs to hover, holds, tracks a lateral setpoint step), `smoke` (vehicle bridge),
  `smoke_runner` (the RL env construct+step on `cuda:0`), and `race_train`/`race_eval` — **real RL
  training**: rsl_rl PPO over `LabVectorizedEnv`, configured via OmegaConf (`_config.py`
  `RunCfg` + `_builders.py`; dotted `key=value` CLI overrides).
- **Tests**: 38 pass (`test_kernel` incl. the Isaac-free import boundary + Hover/Race task
  rules, `test_conversions`, `test_so3` — 14, `test_examples_config`). Whole package
  ruff-clean (incl. the prek hook's ruff 0.15.12 preview).

Verified live (headless boots): vehicle bridge (hover holds vs zero-thrust falls, NED frames
correct), 16-env runner (finite obs/reward, hover beats random), the PD hover
(`held=True, tracked=True`, ~0.045 m steady height overshoot, blue IDR-style scene),
**PPO hover CONVERGES** (4096-env × 200-iter, shaped reward: `race_eval` → `held=True`,
mean_dist 0.335 m / z_err 0.162 m incl. the spawn transient), and **PPO racing TRAINS**
(`task=race`, 4096 × 150: reward +23, episode length pinned at the cap, `race_eval` →
`peak_gates=3/4`, `mean_gates=1.68` — see next-steps #1 for the IDR-matching fixes).

**The hover reward bug (resolved — the key finding).** The first `-dist - 0.1*spin` reward
never converged: being all-negative, plus crash-termination that doesn't bootstrap
(`is_finite_horizon=False`), made *dying optimal* — PPO learned to crash on spawn (mean
episode length **collapsed 227 → 52 steps**, "reward" rose only by ending sooner; `race_eval`'s
0.57 m was the respawn distribution, not a hover). This is why racing (positive progress
reward) trains and naive hover doesn't — sign of survival, not task difficulty. Fix =
standard Isaac Lab quadcopter recipe in `HoverTask.reward`: positive proximity bonus
(`alive + 2·(1-tanh(dist/0.8)) - 0.1·|v| - 0.05·|ω|`) + gamma 0.999. Episode length then
pinned at the 800 cap and reward went strongly positive (+1175 at it 199).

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

1. **`RaceTask` — gate-frame obs + rich spawn DR DONE; RETRAIN to confirm.** The racer
   capped at `mean_gates=1.68` with WORLD-frame obs — the policy had to relearn the gate
   approach per gate orientation. Now ported from IDR's `course_torch` (kept ENU-native):
   - **Gate-frame obs** (`RaceTask.observation`, `OBS_DIM` 18→16): position + velocity
     rotated into the target-gate frame, roll/pitch + gate-relative yaw, body rates, and
     the next gate in this gate's frame. Unit-verified GATE-INVARIANT (same relative pose →
     identical obs across gate orientations); 40 tests pass. This is the `1.7→full-laps`
     lever (replaces the raw world-quaternion + world `gate-pos` obs).
   - **Rich spawn DR** (`RaceTask.initial_state`): IDR's `sample_spawn` — full ±π yaw plus
     velocity / tilt / rate DR (bounds from `RandomSpawnConfig`: 0.5 m/s, π/9, 0.1 rad/s),
     not the old identity-attitude/at-rest spawn. SYNERGISTIC with the obs: a heading-
     invariant approach can only be learned from varied-heading starts.
   - **✅ RETRAINED + VALIDATED (4096×300, run_name=race_gf).** The lever works, with
     nuance. Training reward +23 → ~110-118 (~5x); `race_eval` on model_250 (peak) →
     peak_gates=6 (1.5 laps of the 4-gate diamond, up from 3-4), mean_gates 1.68 → 2.25;
     model_299 → peak 5 / mean 2.06. Caveats, in priority order:
     (a) **Eval spawn is now HARDER** (the new ±π-yaw / velocity DR) than the baseline's
         at-rest spawn, so mean_gates UNDER-states the obs gain (each episode opens with a
         recovery). A fair A/B needs an easy-spawn eval -- wire the spawn bounds through
         play's RunCfg.
     (b) **collide_crash=True A/B → WIN (confirmed the progress-exploit).** With walls
         (run_name=race_wall, same 4096×300; both eval'd no-wall, model_250): mean_gates
         2.25 → **2.80** (+24%), peak 6. And training STABILIZED -- reward held ~155 at the
         800 cap vs the no-wall 117→55 late dip. So the no-wall progress reward WAS a
         loiter exploit that also destabilized PPO; walls remove it and score higher.
         **Default `race` to collide_crash=True** (now CLI-wired: `env.collide_crash=true`).
     (c) **ACTUATION was the next binding limit -- FIXED + validated.** The old runner
         `_action_to_thrust` capped TWR at 2:1. Replaced by a `Quadrotor` airframe
         (geometry + a real thrust curve, `max_thrust` -> TWR; mass stays the
         Articulation's). At TWR 4:1 (`sourceone_racer(max_thrust=4.6)`), `collide_crash=
         True`, model_250 no-wall eval: **mean_gates 2.80 → 3.98 (+42%), peak 6 → 9 (2.25
         laps), reward 155 → 208**. The full validated chain: 1.68 → 3.98 mean, 3-4 → 9
         peak, +23 → 208 reward (gate-frame obs · walls · thrust authority -- each lever
         real, all compound). Remaining gap to IDR's ~18: higher TWR (4→6-8:1), the real
         figure8 track (vs the 4-gate toy), the harder eval spawn, more iters.
     (d) **IDR→IF sim2sim transfer -- ACHIEVED (partial), path (b).** `IDRRaceTask`
         (examples/_idr_task.py) reuses IDR's `RaceCourseTorch.build_obs` inside IF's runner
         (`task=idr`) to emit the byte-exact 20-d NED obs (IF's ENU State -> NED-16 via the
         State accessors; motor_w ~ the last command). IDR's `race_classical/model_199`
         (rsl_rl [128,128], obs 20 -- arch matches IF) LOADS and FLIES on IF's *simpler*
         dynamics: `play task=idr play.checkpoint=.../model_199.pt` -> peak_gates 5/8
         (figure8), mean_gates 0.76, finite. So transfer holds (well above chance) but
         DEGRADES (0.76 vs IDR's native ~18) -- the falsifiable evidence that the DYNAMICS
         gap matters. Next (path a): an `EffectivenessQuadrotor` (Quadrotor plug-in
         reproducing IDR's OQCRL motor lag + curve + drag + yaw, stateful motor_w) to close
         it -- the Quadrotor abstraction is the slot it plugs into. Run: see CLAUDE.md.
     (e) **Path (a) DONE -- faithful transfer in IDR's native ballpark.** Mirrored IDR's
         classical plant as `EffectivenessQuadrotor` (examples/_effectiveness.py): the OQCRL
         model (motor lag -> thrust + drag + yaw, `body_force_torque_accel`) -> a body-FLU
         wrench, byte-faithful to `racer_env._apply_action`. Plugs in via a new direct
         `Actuation.wrench` path + `env.effectiveness=true`; the REAL lagged `motor_w` feeds
         the obs (`set_motor_state`). Full-throttle TWR 9.1:1 (real 5" racer). IF's sim is
         `decimation=1, dt=0.01` == OQCRL 100 Hz, USD mass/inertia + done-semantics
         (out_of_bounds|collided) identical to IDR. Result (`play task=idr
         env.effectiveness=true env.episode_length_s=12 play.steps=1200`): **mean_gates 5.27,
         peak 12** -- vs native `race_classical` ~10.4 mean / 95% survival over ~1150 steps.
         The crude path (b) gave 0.76; faithful (a) at native episode length gives 5.27 (peak
         12 EXCEEDS native mean -> dynamics faithful). KEY CORRECTION: the ceiling is ~10.4
         (race_classical = the 200-it "survive-and-creep" survivor), NOT the ~18 NumPy/
         kinematic figure; and a creeper needs the full 1200-step episode (400 was too short
         -> 1.57). Residual ~2x on the mean = survival/eval-protocol (64 vs 256 spawns, the
         IF-vs-IDR PhysX wrapper), not a gross bug. To close it: native-protocol eval (256
         envs) + a wrench parity unit test.
     (f) **'Classical' is now a FIRST-CLASS IF airframe** (kernel `ClassicalQuadrotor`, not
         the IDR-coupled transfer one). Stateful counterpart to the linear `Quadrotor`:
         first-order motor lag (tau), thrust = max_thrust*w^2 (hover at w=0.5 / action 0 at
         TWR 4), and the OQCRL motor-acceleration reaction torque `i_rotor*dW` on the
         kappa*thrust yaw. `step` -> body-FLU wrench; the runner applies it and **PhysX
         integrates the rotation through the real inertia + gyroscopic coupling** -- no
         kinematic angular-velocity set (the explicit ask). Selectable via
         `env.plant=linear|classical`; reuses the QuadrotorPlant allocation, the dW term
         adds in its FRD->FLU sign. Kernel test (52 pass): motor lags (not instant), hover ~
         m*g at action 0, differential throttle -> nonzero dW yaw. Validated end-to-end at
         256 envs (boots/steps/LEARNS: ep_len 11->118, reward -13->-10.4 over 40 it, no
         OOM). Convergence-to-gates VALIDATED: task=race env.plant=classical, 4096x300,
         model_299 no-wall eval -> mean_gates 4.33, peak 10, reward 217 -- matches/
         beats the linear TWR-4 (3.98/peak 9-10, reward 208) despite the motor lag
         (the symmetric hover-at-action-0 likely helps). Classical is fully
         first-class + trains to the same level. NEXT (assessed): unify linear +
         classical under one `Motor` abstraction (~30-line refactor; roll our own --
         isaaclab_contrib's Thruster isn't importable, lacks the i_rotor*dW reaction,
         and its Multirotor asset competes with IF's vehicle/plant).
     (g) **DONE -- linear + classical unified under one `Motor` abstraction.** `motor.py`:
         `Motor` base + `InstantMotor` (linear curve, no reaction) + `LaggedMotor` (lag +
         the `i_rotor*dW` reaction). ONE `Quadrotor` airframe owns a `Motor` and always
         returns a wrench via `step`; `ClassicalQuadrotor` removed, the runner no longer
         branches on `isinstance` (just `quad.step` / `quad.reset`). `Quadrotor.
         sourceone_racer` -> InstantMotor; `Quadrotor.classical_racer` -> LaggedMotor.
         Borrowed contrib's asymmetric rise/fall tau (`tau_inc`/`tau_dec`; default symmetric
         = validated). PARITY: model_299 replays to mean 4.33 / peak 10 on the unified plant
         -- byte-identical (same reward +0.274) to the pre-refactor ClassicalQuadrotor. 59
         kernel tests pass.
     (h) **Head-to-head: IF racing == IDR (robustness PARITY).** Trained IF on IDR's EXACT
         51-gate recipe -- task=idr (figure8 + 20-d build_obs), env.effectiveness=true (IDR's
         classical plant), gate_bonus 10, rate_penalty 5e-4, 12s episodes, 4096x800 -- and
         evaluated with IDR's eval_compare protocol (examples/race_eval.py: 256 spawns,
         gates frozen at first crash, survival = truncated-not-crashed): **mean_gates 52.99 /
         survival 96.5% / ep_len 1160** vs IDR native **51.0 / 97% / 1165**. Parity within
         unseeded-spawn noise (IF edges gates). The earlier sim2sim "5.27 gap" was eval
         protocol (64 spawns, 400 steps, time-averaged metric) + transferring IDR's WEAKER
         200-it survivor, NOT a robustness deficit. So IF's racing INTEGRATION (runner /
         training / obs / course) reproduces IDR. Open follow-up: IF's OWN LaggedMotor plant
         at the full figure8 budget (the integration -- the moat -- is now proven).
     (i) **IF's OWN LaggedMotor plant at full figure8 budget -- robustness parity, gates
         TWR-limited.** Wired IF's real motor state into the obs (LaggedMotor.state ->
         Quadrotor.motor_state -> runner -> IDRRaceTask.set_motor_state). Trained task=idr
         env.plant=classical (NO effectiveness model), 4096x800, same recipe. Survival eval
         (256 spawns): **mean_gates 33.12 / survival 98.8% / ep_len 1186** (1024-env run:
         29.18 / 99.6%). SURVIVAL is parity-plus (98.8% >= IDR's 97% -- IF's own plant is the
         MOST robust of the three). GATES (33) trail IDR's 51 because IF's LaggedMotor
         defaults to ~4:1 TWR vs IDR's effectiveness ~9:1 (42 N full-throttle): at half the
         thrust authority the racer flies conservatively -> more survival, fewer gates. The
         gate gap is the TWR knob (max_thrust) + the simpler model (no body drag), NOT plant
         fidelity. CONFIRMED: a TWR-9 LaggedMotor (max_thrust 10.6, env.max_thrust now wired) ->
         mean_gates 47.65 / survival 94.1% -- raising TWR 4->9 took gates 33->47.65
         (+44%, within ~7% of IDR's 51) and survival 98.8->94.1% (the speed/survival
         trade). So IF's OWN plant matches IDR at matched TWR; the residual ~7% is the
         simpler model (no body drag) + slightly less convergence (reward 535 vs 619). Infra note:
         the repeated 4096 sim-init crashes were a CONCURRENT kit process (kvdb-lock=1 on
         every crash, 0 on every success) -- not the plant; cleared, then 4096 ran.
   THEN, for consistent full laps:
   - **`collide_crash=True`** for IDR parity (gates become walls) — defer until the above
     trains, else it just adds crashes.
   - **Real track**: port `RaceTrackConfig`/figure8 over the placeholder diamond (wire gate
     geometry through `RunCfg`/`_builders`); more iterations than 150.
   - **Visual gates**: a `_setup_scene` gate-spawn hook for a windowed demo (rewards use
     virtual gate planes, no meshes).
   - Hover polish (optional): tighten `pos_scale`, add an action-rate penalty.
2. **DONE — migrated off the deprecated API.** `ArticulationVehicle` applies wrenches via
   `permanent_wrench_composer.set_forces_and_torques`.
3. **DONE — the SITL half is live.** `isaacflight.mavlink` (codec / transport / timeout-
   aware `LockstepSession` / `Px4Backend` / runner), loopback-tested; PX4 flies the Isaac
   drone to a stable hover (see docs/SITL_BACKEND.md, docs/OFFBOARD.md).
4. **Aerial manipulator** — the articulated case (base + rotor links + arm joints): the
   `Actuation.joint_effort`/`joint_position` channels + a manipulation `Task`. This is the
   niche/moat (a floating-base Articulation; rigid-free-flyer RL incumbents don't target it).
5. **DONE — assets vendored.** `racer.usd` (IDR, same author) + `iris.usd` (Pegasus,
   BSD-3) ship in `isaacflight/assets` with provenance in NOTICE.md; `conf/` is packaged;
   no `parents[4]` reaches remain. (Visual gate meshes remain demo-only.)
6. **Optional polish** — `conversions`→`so3` euler dedup DONE (thin delegates); nudge
   dome/key/gain knobs to match IDR's demo.gif more closely.

## Known issues / caveats

- **First boot is slow** (shader warmup) and `sim_app.close()` can hang — verify headless via
  background boot + poll the result file.
- Lighting/visuals can only be confirmed in a **windowed** run (headless has no render).
- The PD hover's ~0.045 m height overshoot is integrator-convergence-limited at 400 steps —
  stable, within tolerance, not chased further.
- The kernel's `runners.py` `VectorizedRunner` ABC is documentation-shaped; the concrete
  `LabVectorizedEnv` *realizes the role* as a `DirectRLEnv` rather than subclassing it
  (DirectRLEnv already owns batched stepping).
