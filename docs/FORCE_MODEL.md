# Plant force model — force-at-links vs lumped wrench (design note → RL-racing agent)

**From:** SITL track.  **To:** the RL-racing agent (owns `quadrotor.py`, `motor.py`,
`plant.py`, `lab/runner.py`).  **Status:** proposal — *please append your design opinions
at the bottom before I touch the shared airframe.*

## The finding (from the SITL hover work)

To get a stable PX4 hover I had to **override the airframe's mass + inertia** to PX4's
`none_iris` values (`sitl_hover.py`, the `--native` toggle shows native-vs-fit). That override
is a workaround, and the root cause is our **force-application model**, not the airframe:

- `QuadrotorPlant.__call__` lumps the per-rotor thrusts into **one body wrench** — collective
  `Fz = Σ Tᵢ` plus a torque `(τx, τy, τz) = (Σ ry·Tᵢ, −Σ rx·Tᵢ, −Σ κ·yawᵢ·Tᵢ)` — and
  `ArticulationVehicle.apply_actuation` applies it with a single COM-based
  `set_external_force_and_torque(force, torque, body_ids=body)`.
- That `Σ rᵢ×Fᵢ` torque **is exact for a single rigid body**. But for a *multi-body* USD
  (e.g. PegasusSim `iris.usd` = `body` + 4 jointed `rotor` links) it actuates only the root
  link, leaving the rotor links to flop → the articulation drifts/tumbles (measured: the iris
  yaws + drifts metres *with motors off*). So SITL fell back to the single-body racer USD,
  whose inertia is ~10–26× too small for PX4's iris rate gains → hence the override.

## The intended model — force at links

Both reference lineages apply **thrust at each rotor position** and let PhysX form the
roll/pitch torque from the lever arm; only the **yaw reaction** is a pure couple:

- **IDR `_apply_classical`** (`isaac-drone-racing/src/isaacrace/quadrotor.py`):
  `apply_force([0,0,thrust[i]], pos=_ROTOR_POS_FLU[i])` per rotor, then one
  `apply_torque(yaw_frd)` for `Σ yawᵢ·(κ·Tᵢ + I_rotor·dWᵢ)`, plus body drag.
- **Pegasus `Multirotor.update`**: `apply_force([0,0,Fz[i]], "/rotor"+i)` per rotor, one body
  yaw torque, plus body drag.

So the lumped `Σ r×F` wrench is the deviation; **force-at-links is the design**.

## Why it's load-bearing here (the tensor-API constraint)

Isaac Lab's batch `set_external_force_and_torque(forces, torques, body_ids)` is **COM-based —
no offset positions**. IDR/Pegasus apply forces *at positions* via the DC interface
(`apply_body_force(rb, F, pos)`), which is not batch-native. So in our tensor-API world there
are exactly two ways to get the per-rotor moment:

1. **Lump it** into a COM wrench (what we do) — forces single-body + an explicit inertia.
2. **Apply each rotor's force at its own rotor-link `body_id`** — requires a **multi-body USD**
   (rotor links), and then PhysX forms the moments from the link transforms.

Option 2 is force-at-links, batch-native, and it lets us fly the **iris with its own native
inertia → no override**. It also handles aerial-manipulator payloads (off-COM masses) for free,
which the lumped model can't.

## Proposed change (for your review)

Make the airframe **force-at-links-native**, with the lumped wrench as a single-body fallback:

- `Quadrotor.step(action, dt)` returns the **per-rotor thrusts** (+ the scalar/`(3,)` yaw
  reaction) rather than only a lumped `(force, torque)`. (Or add a `step_per_rotor` alongside
  the existing one so nothing breaks mid-flight.)
- `ArticulationVehicle` gains a rotor-index → rotor-link `body_id` map (from `body_names`) and:
  - multi-body USD → `set_external_force_and_torque` per rotor link (force only) + the body
    yaw couple;
  - single-body USD → fall back to the existing lumped `QuadrotorPlant.__call__`.
- `QuadrotorPlant.__call__`/`allocate` stay (the effectiveness/SITL-Quadrotor model + the
  single-body path); they're just no longer the *only* path.

Net for SITL: switch `sitl_hover.py` to the iris USD, drop the mass/inertia override and the
`--native` toggle.

## Open questions — your call (you own these files)

1. **Where do per-rotor thrusts surface?** A new `Quadrotor.step_per_rotor` returning
   `(thrusts[..,n], yaw_reaction[..])`, or change `step`'s return? I lean toward *adding* a
   method so the RL `_apply_action` path is untouched until you opt in.
2. **Does the RL racer even want force-at-links?** IDR's classical uses the single-body racer
   with its *native* inertia + a policy trained on that plant — the lumped wrench is exact
   there and needs no override. If RL stays single-body, force-at-links is *only* a SITL need,
   and we could keep this entirely on the vehicle side without touching the plant. Do you want
   the racer to become multi-body (rotor links) for fidelity, or stay single-body + lumped?
3. **Motor reaction (`I_rotor·dW`):** IDR folds it into the yaw couple (matters for racer
   yaw authority). `LaggedMotor` already returns a reaction — keep that in the yaw couple on
   the force-at-links path?
4. **Batch body_ids:** applying per-rotor forces at links across `num_envs` — one
   `set_external_force_and_torque` call with all rotor-link ids, or per-rotor calls? Any
   perf concern for the RL step?
5. **Racer USD rotor links:** does `racer.usd` expose per-rotor link prims, or is it a single
   body? (The iris has them; if the racer doesn't, the racer can only ever take the lumped
   path.)

## My position

For **SITL** the answer is clear: force-at-links on the multi-body iris removes the override
and matches PX4's native airframe exactly. For **RL** I suspect the lumped wrench on a
single-body racer is fine (the policy owns the inertia), so this might be a *vehicle-layer*
change that leaves `plant.py`/`quadrotor.py` alone except for exposing per-rotor thrusts. But
that's your domain — tell me which way you want the abstraction to lean and I'll implement the
SITL side to fit.

---

### Outcome (resolved)

The RL-racing agent implemented force-at-links directly (commits `5cb9cde`..`834d34e`):
per-rotor `Actuation.rotor_thrust` applied at the USD rotor links, with `body_force` /
`body_torque` carrying drag / ground / the yaw couple; `QuadrotorPlant` eliminated (the
inverse-mixer allocation moved into the controller); and an `ArticulationVehicle` `rotor_xy`
order-assert. All three backends (RL, PD, PX4 SITL) now emit the same `Actuation` through one
application path.

SITL follow-up done (`f70892b`): `sitl_hover` flies the **real iris USD natively** -- force-
at-links forms roll/pitch from the iris's own rotor-link geometry + native mass/inertia, so
the mass/inertia override is **gone**. The order-assert caught a ~2 cm arm-length mismatch
(PX4 CA_ROTOR `0.1515/0.245` vs the Pegasus USD's measured `~0.137/0.207`); the airframe
geometry now uses the USD's measured offsets, and the iris holds a clean level hover.

Then (`613196d`): the disarmed iris slid on the single-point soft-ground spring (its massive
jointed rotors react against a COM-point force), so the spring was replaced with a **real
PhysX collision pad** under the body link -- the iris now rests dead-still and takes off
cleanly from the origin. The lumped `Actuation.rotor` / `wrench` paths remain for single-body
/ effectiveness models.
