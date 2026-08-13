# Safe residual PPO overnight testing plan

## Final disposition

Use the nominal geometric tracking controller. Both residual-PPO protocols
below failed the unchanged acceptance criteria, and no trained residual
checkpoint is approved for controller use. Further adaptive or residual work
must remain opt-in research and must beat the same paired multi-seed baseline
before this decision changes.

The measured-`d_j` PPO-gating design is separate from the failed acceleration-
residual checkpoints below. It completed three independent 600k-step runs and
50 unseen paired 50-second episodes per seed. All three passed its gate: zero
safety terminations, non-worse mean position/attitude/cable metrics, and at
least 50% paired wins for every metric. The analytical augmentation is
accepted; the nominal geometric controller remains the controller and fallback.
This does not constitute Isaac/PhysX or hardware validation.

The next-fidelity causal-UDE candidate removes direct `d_j` access and estimates
disturbance from 40 ms delayed, noisy payload/cable kinematics with 2%
measurement dropout. Its full three-seed validation is complete. Seeds `17`,
`29`, and `43` each trained for 600,000 steps and passed the unchanged gate on
50 paired unseen 50-second episodes: zero terminations, position changes of
`-0.229%` to `-0.263%`, attitude changes of `-13.58%` to `-15.86%`, and cable
changes of `-17.84%` to `-20.49%`. Position wins were `90-94%`, attitude wins
were `88-92%`, and cable wins were `100%`. The estimator-based bounded gate is
therefore accepted for the analytical synthetic-sensor model, but not for
Isaac/PhysX, flight-computer timing, or hardware.

The non-reduced physical-realization gate is rejected at its current fidelity.
Its nominal
orbit is stable, but the geometric fallback leaves the recovered-lift safe
cone under the original 10% payload uncertainty on two of five unseen seeds.
The measured boundary on those hard seeds is survival at 2% and failure at
5%. At 2%, the first physical-specific 8,192-step PPO probe improved position
but regressed attitude and cable length. A second 8,192-step probe separated
transverse and parallel `d_j` gates and used exact fallback for all nonpositive
actions; it learned a mean gate of only `4.12e-5` and still missed the paired
win-rate/non-regression requirement. Both had zero terminations. No long run is
authorized by these results. The 5-10% cases remain controller robustness
tests; do not weaken their termination threshold or use PPO training to
conceal baseline failure. Stabilize the geometric realization over the 10%
payload mass/inertia distribution before another physical PPO candidate.

## Objective

Determine whether residual PPO improves the nominal geometric controller over
50-second circle rollouts with zero injected disturbance and independently
randomized payload mass and principal inertias within +/-10%.

The previous policy is the reference failure case: it reduces the initial
position transient but creates persistent long-horizon position and attitude
oscillation.

## Candidate controller

- Six residual actions remain corrections to desired payload linear and angular
  acceleration.
- Linear and angular residual limits are both reduced from `2.0` to `0.5`.
- Applied actions use a first-order filter with `tau = 0.10 s`.
- Episodes last `50 s` (`2,500` control steps at `50 Hz`).
- Circle phase is randomized, while the reference is translated so every reset
  begins without a position discontinuity.
- Reward is the geometric baseline tracking cost minus PPO tracking cost, with
  action and action-rate penalties of `0.05` and `0.10`.
- PPO uses `gamma = 0.9995`, giving an approximate 40-second discount horizon.

## Test stages

1. Unit tests: seeded reset, zero-action equivalence, domain bounds, filter
   response, phase handling, reward identity, and nominal-dynamics equivalence.
2. Smoke train: short PPO optimization followed by a complete 50-second rollout.
3. Overnight train: independent seeds `17`, `29`, and `43`, each for `600,000`
   environment steps.
4. Paired evaluation: each candidate and the zero-residual controller use the
   same 50 unseen domain/initial-condition samples beginning at seed `1000`.
5. Plot one fixed representative rollout for each training seed. Selection is
   based on aggregate evaluation, never on the representative plot alone.

## Acceptance criteria

A seed passes only if all of the following hold over the paired evaluation:

- no policy safety termination;
- mean position RMSE improves by at least 5%;
- position-RMSE win rate is at least 70%;
- mean attitude error is no more than 10% worse than the geometric baseline;
- attitude-error win rate is at least 50%;
- cable-length RMSE is no more than 10% worse than the geometric baseline.

If no seed passes, retain the geometric controller and treat PPO as rejected for
this design. Do not promote a checkpoint based only on lower initial peak error.

## Artifacts

Each seed writes checkpoints, TensorBoard events, evaluation JSON, and PNG plots
under `train_out/geometric_residual_ppo_safe_50s_seed<seed>/`. The aggregate
verdict is written to `train_out/geometric_residual_ppo_safe_50s_summary.md` and
the overnight console log to `train_out/geometric_residual_ppo_safe_50s.log`.

## Result: all three seeds FAILED

`train_out/geometric_residual_ppo_safe_50s_summary.md`:

| Seed | Position change | Position wins | Attitude change | Attitude wins |
|---|---:|---:|---:|---:|
| 17 | -4.7% | 100.0% | +158.3% | 0.0% |
| 29 | +3.3% | 22.0% | +660.0% | 0.0% |
| 43 | -3.5% | 62.0% | +581.9% | 0.0% |

Every seed failed the attitude-mean and attitude-wins checks by a wide margin,
even with position roughly flat or slightly improved. A single shared action
scale and cost weight across the linear and angular residual halves lets PPO
trade attitude for position, because rotational excitation is weaker than
translational excitation on this trajectory (the same asymmetry that made
`paper_sim`'s L1/UDE torque channel converge slower than its force channel).

## Attitude-weighted redesign

`env.py`'s `RewardWeights` now penalizes the linear and angular residual halves
independently (`action_linear`/`action_angular`,
`action_rate_linear`/`action_rate_angular`), the attitude tracking weight is
raised `1.0 -> 4.0`, and `--angular-residual-limit` was cut `0.5 -> 0.15` so the
policy has much less authority to swing payload attitude. `run_attitude_fix.sh`
ran the identical three-seed/600k-step/paired-50-episode protocol with these
settings under `train_out/geometric_residual_ppo_attitude_fix_seed<seed>/`, with
the acceptance criteria above unchanged. The completed result is recorded
below.

## Attitude-weighted redesign result: still FAILED, but the gap shrank ~7-8x

`train_out/geometric_residual_ppo_attitude_fix_summary.md`:

| Seed | Position change | Position wins | Attitude change | Attitude wins |
|---|---:|---:|---:|---:|
| 17 | -0.3% | 38.0% | +21.8% | 0.0% |
| 29 | -3.2% | 84.0% | +36.8% | 0.0% |
| 43 | -9.6% | 90.0% | +23.3% | 0.0% |

All three seeds still fail the gate (attitude-mean must be `<=10%` worse,
attitude-wins `>=50%`). Attitude regression fell from `158-660%` to `22-37%`
worse than baseline, and seed 43 now individually passes both position
checks — direction confirmed, magnitude insufficient. Attitude win-rate is
still exactly `0%` on every seed: the policy never beats the baseline's
attitude on a single episode, it has just stopped losing by as much. This is
consistent with the residual still being a lumped, undifferentiated corrector
for the rotation channel rather than one that knows *why* attitude is off
(mass vs. inertia vs. nothing). Do not keep tuning the attitude weight/angular
limit as a free parameter search. Retain the nominal geometric tracking
controller. If residual PPO is revisited as a separate research task, first
provide an explicit fast parametric estimate (mass/inertia, in the spirit of
`automatica_simulation`'s `structured_adaptive.py`) as an auxiliary observation
and rerun the unchanged gate.
