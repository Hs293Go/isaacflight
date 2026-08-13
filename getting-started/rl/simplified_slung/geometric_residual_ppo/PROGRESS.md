# Multi-UAV geometric-control PPO progress

Last updated: 2026-07-30

## Current decision

The nominal geometric tracking controller remains the multi-UAV controller and
fallback. The original six-dimensional PPO acceleration residual and its
attitude-weighted redesign are rejected: neither passed the three-seed paired
gate because both degraded payload attitude.

The separate measured-`d_j` PPO gate is accepted as an analytical disturbance
augmentation. PPO controls only one nonnegative compensation gate per cable;
measurements are bounded, filtered, rate limited, held across dropouts, ramped
in, and capped at 50% compensation. Minimum action recovers the geometric
controller exactly.

## Completed validation

`run_dj_gated_validation.sh` trained seeds `17`, `29`, and `43` for 600,000
steps each with 50-second episodes. Each checkpoint was evaluated on the same
50 paired unseen 50-second episodes beginning at seed `1000`.

| Training seed | Position change | Position wins | Attitude change | Attitude wins | Cable change | Cable wins |
|---|---:|---:|---:|---:|---:|---:|
| 17 | -0.258% | 90% | -16.47% | 92% | -19.39% | 100% |
| 29 | -0.240% | 92% | -13.82% | 86% | -17.55% | 100% |
| 43 | -0.271% | 96% | -16.59% | 92% | -19.92% | 100% |

All policy and baseline rollouts had zero safety terminations. All three
training seeds passed the predefined gate: non-worse mean position, attitude,
and cable-length metrics with at least 50% paired wins for every metric.

## Artifacts

Checkpoints:

- `train_out/dj_gated_ppo_validation_seed17/final_model.zip`;
- `train_out/dj_gated_ppo_validation_seed29/final_model.zip`;
- `train_out/dj_gated_ppo_validation_seed43/final_model.zip`.

Aggregate summary:
`train_out/dj_gated_ppo_validation_summary.md`.

Each seed directory contains `evaluation_50s_50episodes.json`. The complete
console log is `train_out/dj_gated_ppo_validation.log`. Plot path: none.

## Caveat and next step

This validates the measured-disturbance augmentation only in the analytical
control-affine plant with synthetic bounded `d_j`, Gaussian measurement noise,
and random dropouts. It is not an Isaac/PhysX, onboard-estimator, delay, or
hardware validation.

## Causal UDE validation: PASS

The next-fidelity candidate replaces direct `d_j` access with the causal,
velocity-only UDE in `paper_sim/ude_estimator.py`. It follows the validated
implementation in the sibling `Automatica2026Simulation/paper_sim_ude`
prototype. The estimator uses only delayed/noisy payload and cable kinematics,
the control actually applied to the plant, and its internal filter state; true
`d_j` is used only to score estimator error. The PPO action remains only the
nonnegative per-cable compensation gate, with the existing clipping, low-pass
filter, rate limit, one-second ramp, dropout hold, and 50% authority cap.

The current analytical sensor model uses a `0.04 s` causal delay, `0.01 m/s`
payload-velocity noise, `0.005 rad/s` payload-rate noise, `0.005 1/s` cable
chart-rate noise, `0.005 m/s` length-rate noise, and `2%` random measurement
dropout. A 16,384-step CPU PPO probe produced
`train_out/dj_ude_gated_ppo_probe1/final_model.zip`. It had zero terminations in
both paired evaluations:

| Evaluation | Position | Position wins | Attitude | Attitude wins | Cable | Cable wins | Mean gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10 x 10 s | -0.144% | 90% | -8.32% | 100% | -17.94% | 100% | 0.225 |
| 5 x 50 s | -0.349% | 100% | -18.12% | 100% | -22.22% | 100% | 0.234 |

The fixed-action diagnostic also remained stable over five 10-second seeds;
raising compensation from off to the 50% cap reduced attitude and cable error.
Fourteen focused tests and Ruff pass. Plot path: none.

`run_dj_ude_validation.sh` completed seeds `17`, `29`, and `43` at 600,000
steps each, then evaluated every checkpoint on the same 50 paired unseen
50-second episodes beginning at seed `1000`:

| Training seed | Position change | Position wins | Attitude change | Attitude wins | Cable change | Cable wins | Mean gate |
|---|---:|---:|---:|---:|---:|---:|---:|
| 17 | -0.243% | 90% | -15.86% | 88% | -19.35% | 100% | 0.199 |
| 29 | -0.229% | 92% | -13.58% | 92% | -17.84% | 100% | 0.189 |
| 43 | -0.263% | 94% | -15.52% | 92% | -20.49% | 100% | 0.212 |

All policy and baseline rollouts had zero safety terminations. Every seed
passed all predefined mean and paired-win checks, so the causal-UDE gate is
accepted for this analytical synthetic-sensor model.

Final checkpoints and evaluation JSON files are under
`train_out/dj_ude_gated_ppo_validation_seed<seed>/`. The aggregate verdict is
`train_out/dj_ude_gated_ppo_validation_summary.md`, and the complete console log
is `train_out/dj_ude_gated_ppo_validation.log`. Plot path: none. The detached
tmux session exited normally after completion at `2026-07-30 04:54 EDT`.

This is still an analytical control-affine experiment with a synthetic sensor
model, not an Isaac/PhysX, flight-computer timing, or hardware validation. The
next fidelity step is to reproduce the estimator and bounded compensation gate
in the Isaac/PhysX multi-UAV plant without granting PPO direct ground-truth
disturbance access.

## Non-reduced physical-realization gate: PPO probes rejected

Direct migration to PhysX exposed a missing interface: the analytical geometric
controller outputs auxiliary cable commands, while PhysX needs physical per-UAV
lift and torque. `paper_sim/nonreduced_attitude.py` now supplies an intermediate
gate from the sibling derivation. It recovers physical lift vectors, reconstructs
cable state from per-UAV geometry, and realizes lift direction through per-UAV
geometric SO(3) loops. PPO and the UDE run at 50 Hz; attitude realization runs at
the 200 Hz physics substep. This remains an analytical plant, not PhysX.

The exact nominal orbit is stable for 10 seconds: final position error
`0.000229 m`, cable-length error norm `1.45e-8 m`, essentially zero UAV attitude
error, and peak recovered lift `17.99 N`. A gain sweep selected
`b_omega=5`, `b_r=20` as the least aggressive tested pair that survived both
the initial-condition-only and full seed-6000 cases. The sibling's `3/10` tune
failed this distribution; `8/30` increased cable error and lift demand, while
increasing the `0.08 s` attitude-reference filter lag was destabilizing.

The hard unseen seeds show payload mass/inertia mismatch is the dominant
physical-realization failure:

| Payload uncertainty | Seed 6103 | Seed 6104 |
|---:|---:|---:|
| 0% | 10.0 s survive | 10.0 s survive |
| 2% | 10.0 s survive | 10.0 s survive |
| 5% | fail at 8.24 s | fail at 8.36 s |
| 8% | fail at 6.32 s | fail at 5.84 s |
| 10% | fail at 5.60 s | fail at 5.12 s |

The causal UDE's bounded `d_p`/`d_r` channels now enter the paper's exact
pre-allocation cancellation slots using the mean PPO confidence gate. Minimum
action still recovers geometric control exactly. Fixed 25% and 50%
compensation did not improve the hard seeds, so PPO is not being used to hide
the 5-10% robustness failure.

Within the verified 2% envelope, the control-affine seed-17 checkpoint
transferred safely but failed the performance gate over five new paired
10-second episodes (seed 6200): zero terminations, position `-1.484%` with
100% wins, attitude `+0.185%` with 20% wins, and cable `+6.497%` with 0% wins.
This is a zero-shot result and is not directly comparable to its training
plant.

The first 8,192-step physical-specific PPO probe completed in detached tmux.
Its five paired 10-second episodes beginning at seed 6300 had zero
terminations, but it failed the performance gate: position improved `2.763%`
with 100% wins, while attitude worsened `0.514%` with 0% wins and cable RMSE
worsened `7.753%` with 0% wins. Its mean gate was `0.257`. Checkpoint and
evaluation:

- `train_out/dj_ude_physical_ppo_probe1/final_model.zip`;
- `train_out/dj_ude_physical_ppo_probe1/evaluation_10s_5.json`.

A diagnostic fixed-gate sweep showed that reducing total compensation authority
shrinks but does not remove the tradeoff. Splitting each `d_j` into transverse
`Xi_j d_j` and parallel `n_j^T d_j` gates also produced no fixed non-regressing
setting. `geometric_ppo/physical_channel_env.py` therefore tested six
safe-centered, state-dependent gates: nonpositive policy actions select exact
zero compensation, while positive actions opt in to bounded compensation.

That 8,192-step split-channel probe also completed in detached tmux. On five
paired 10-second episodes beginning at seed 6600 it had zero terminations but
learned to opt out: mean gate `4.12e-5`. Relative to the fallback, position
changed `+0.000021%` with 20% wins, attitude `-0.000093%` with 100% wins, and
cable RMSE `+0.001784%` with 0% wins. It therefore fails the unchanged
non-regression/win-rate gate and does not justify a long run. Artifacts:

- `train_out/dj_ude_physical_channels_ppo_probe1/final_model.zip`;
- `train_out/dj_ude_physical_channels_ppo_probe1/evaluation_10s_5.json`.

Decision: retain the geometric fallback and the already accepted control-affine
causal-UDE result. Do not advance this non-reduced realization to a long PPO or
claim PhysX readiness. The next issue is controller-level robustness to payload
mass/inertia mismatch: first stabilize the fallback across the original 10%
distribution, preferably with structured payload-parameter estimation or
adaptation, then retest bounded `d_j` compensation. Plot path: none.
