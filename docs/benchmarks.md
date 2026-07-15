# Benchmarks

Measured numbers for the two performance surfaces: the **torch kernel** (controllers,
estimation, airframe — no sim) and the **full env** (PhysX articulations through
`LabVectorizedEnv`). Every incumbent framework publishes throughput tables; these are
ours, with the harnesses in-repo so the numbers are reproducible on your hardware:

```bash
# kernel (torch-only, ~1 min)
env -u PYTHONPATH uv run python scripts/bench_kernel.py

# full env FPS vs num_envs (needs the isaaclab group + a GPU)
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    python scripts/bench_env.py --headless
```

## Kernel micro-benchmarks

Machine: NVIDIA GeForce RTX 3080 (10 GB), torch 2.7.0+cu126, 10 CPU threads.
Median of 5 measurement windows, warmup + `cuda.synchronize` around each; batched
random inputs (`scripts/bench_kernel.py`, 2026-07).

### Median iterations/sec (higher is better)

| op | device | n=1 | n=64 | n=1024 | n=16384 |
|---|---|---|---|---|---|
| so3.quat_to_matrix | cpu | 16,934 | 16,060 | 11,390 | 3,268 |
| so3.quat_to_matrix | cuda | 7,882 | 8,231 | 8,037 | 8,090 |
| so3.quat_multiply | cpu | 30,037 | 27,821 | 20,307 | 5,569 |
| so3.quat_multiply | cuda | 10,135 | 10,411 | 10,192 | 10,372 |
| so3 euler->quat->euler | cpu | 9,824 | 9,306 | 7,091 | 1,818 |
| so3 euler->quat->euler | cuda | 3,850 | 4,044 | 3,844 | 3,995 |
| ClassicalControllerBackend state->wrench | cpu | 5,684 | 5,019 | 2,658 | 256 |
| ClassicalControllerBackend state->wrench | cuda | 2,313 | 2,335 | 2,340 | 606 |
| Quadrotor.thrusts cmd->force | cpu | 58,359 | 55,001 | 40,175 | 4,914 |
| Quadrotor.thrusts cmd->force | cuda | 30,503 | 31,741 | 31,281 | 30,896 |
| ESKF predict+update | cpu | 1,970 | 1,042 | 452 | 33 |
| ESKF predict+update | cuda | 847 | 827 | 829 | 273 |

### Throughput: batch elements/sec (rate × n)

| op | device | n=1 | n=64 | n=1024 | n=16384 |
|---|---|---|---|---|---|
| so3.quat_to_matrix | cpu | 1.69e+04 | 1.03e+06 | 1.17e+07 | 5.35e+07 |
| so3.quat_to_matrix | cuda | 7.88e+03 | 5.27e+05 | 8.23e+06 | 1.33e+08 |
| so3.quat_multiply | cpu | 3.0e+04 | 1.78e+06 | 2.08e+07 | 9.12e+07 |
| so3.quat_multiply | cuda | 1.01e+04 | 6.66e+05 | 1.04e+07 | 1.7e+08 |
| so3 euler->quat->euler | cpu | 9.82e+03 | 5.96e+05 | 7.26e+06 | 2.98e+07 |
| so3 euler->quat->euler | cuda | 3.85e+03 | 2.59e+05 | 3.94e+06 | 6.55e+07 |
| ClassicalControllerBackend state->wrench | cpu | 5.68e+03 | 3.21e+05 | 2.72e+06 | 4.2e+06 |
| ClassicalControllerBackend state->wrench | cuda | 2.31e+03 | 1.49e+05 | 2.4e+06 | 9.93e+06 |
| Quadrotor.thrusts cmd->force | cpu | 5.84e+04 | 3.52e+06 | 4.11e+07 | 8.05e+07 |
| Quadrotor.thrusts cmd->force | cuda | 3.05e+04 | 2.03e+06 | 3.2e+07 | 5.06e+08 |
| ESKF predict+update | cpu | 1.97e+03 | 6.67e+04 | 4.63e+05 | 5.41e+05 |
| ESKF predict+update | cuda | 847 | 5.29e+04 | 8.49e+05 | 4.48e+06 |

### What the kernel numbers say

- **CUDA is launch-overhead-bound below ~1024 envs**: every op's GPU rate is flat from
  n=1 to n=1024 — the kernel launches, not the math, set the pace. Single-env work
  (the SITL/lockstep lane) is 2–4× faster on CPU across the board, so the two-runner
  split is also the right *device* split.
- **The ESKF is the one truly GPU-shaped workload** (batched 15×15 matmuls): at 16k
  envs the CPU needs ~30 ms per predict+update cycle (non-viable for a 100 Hz filter
  sweep) while CUDA does it in ~3.7 ms. This is what makes the 4096-vector
  classical-tuning story (`classical_sweep`) practical.
- **`ClassicalControllerBackend` barely gains from the GPU** (dozens of tiny elementwise kernels per
  step). If it ever matters at scale, `torch.compile`/CUDA-graph capture is the known
  lever — not rewriting the math.

## Full-env throughput (FPS vs num_envs)

Protocol (matches OmniDrones RA-L Table III so the numbers compare): step
`LabVectorizedEnv` (PhysX articulation racer + `HoverTask` obs/reward + airframe motor
model) with random actions; report total env-steps/sec = steps × num_envs / wall time
after warmup. Harness: `scripts/bench_env.py`.

Measured (RTX 3080, Isaac Sim 5.1 / Isaac Lab 2.3, headless, random actions, 300
timed steps after 50 warmup; 2026-07):

| num_envs | env steps/sec |
|---|---|
| 1024 | 253,578 |
| 2048 | 570,674 |
| 4096 | 925,691 |

Scaling is super-linear from 1024 to 4096 (the GPU is still under-occupied at 1024 —
consistent with the kernel finding that CUDA is launch-bound at small batches).
Protocol caveat when comparing to OmniDrones' 732k FPS: their number has a policy in
the loop (inference cost included); ours is random actions. Like-for-like, run your
policy through `race_eval` and time it.

For context, the incumbents' published numbers — read them with their architectures in
mind, not as like-for-like:

| framework | claim | context |
|---|---|---|
| OmniDrones (RA-L'24) | 732k FPS @ 4096 envs | RTX 4090, Isaac Sim 2022.2, policy in loop — the directly comparable protocol |
| Aerial Gym (RA-L'25) | up to 4.43M steps/s @ 65k envs | RTX 3090, **Isaac Gym Preview** single rigid bodies + custom lightweight physics — no USD/articulation/Omniverse overhead, a different (cheaper) simulation contract |
| isaac-drone-racing | ~257k steps/s | the lineage isaacflight's runner derives from (see README) |

isaacflight deliberately pays the PhysX-articulation + USD price because the roadmap
(aerial manipulation = floating-base articulations with actuated joints, render-rate
sensors) needs exactly that machinery; a single-rigid-body fast path can't host it.
