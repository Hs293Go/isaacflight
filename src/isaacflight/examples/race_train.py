"""Train a PPO policy (race by default, or hover) on `LabVectorizedEnv` via rsl_rl.

The RL counterpart to `examples/classical_nav.py`: instead of a hand-tuned PD
backend, a PPO policy learns the per-rotor commands for the injected kernel
Task (`task=race` gate course | `task=hover`), thousands of GPU-parallel envs at
once. This realizes the kernel's
`VectorizedRunner` role end to end -- `LabVectorizedEnv` (a `DirectRLEnv`) wrapped
for rsl_rl, trained by `OnPolicyRunner`.

Config: the `--device` launcher flag is argparse; everything else is a dotted
`key=value` override over `_config.RunCfg` (see that module). Checkpoints land in
`train_out/<run_name>/`; `race_eval.py` rolls the latest out. The verdict is mirrored
to a result file before `sim_app.close()` (which can hang), so completion is pollable.

Headless-only: training never needs a viewport and rendering thousands of envs each
step is pointless (watch `race_demo`). Run unbuffered (`python -u`) -- Isaac's hard
exit discards buffered stdout, so without `-u` the per-iteration logs look like a hang:

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -u -m isaacflight.examples.race_train env.num_envs=4096
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train a PPO policy (task=race|hover)")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()  # overrides: dotted key=value for OmegaConf
# Headless-only trainer: a windowed run renders every one of the thousands of envs each
# step (infeasible -- it hangs), and training never needs the viewport. Force it.
args.headless = True

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaacflight.examples._builders import make_agent_cfg, make_env_cfg  # noqa: E402
from isaacflight.examples._config import load_run_cfg, log_dir_for  # noqa: E402
from isaacflight.lab.runner import LabVectorizedEnv  # noqa: E402

_OUT = "/tmp/isaacflight_race_train.txt"  # noqa: S108  (pollable verdict mirror)

lines = []
try:
    cfg = load_run_cfg(overrides)
    env_cfg = make_env_cfg(
        cfg, num_envs=cfg.env.num_envs, seed=cfg.agent.seed, device=args.device
    )
    env = RslRlVecEnvWrapper(LabVectorizedEnv(env_cfg))  # DirectRLEnv -> rsl_rl VecEnv
    agent_cfg = make_agent_cfg(cfg, device=args.device)

    log_dir = log_dir_for(cfg)
    print(
        f"[train] num_envs={cfg.env.num_envs} iters={cfg.agent.max_iterations} "
        f"device={args.device} log_dir={log_dir}",
        flush=True,
    )
    runner = OnPolicyRunner(
        env, agent_cfg.to_dict(), log_dir=str(log_dir), device=args.device
    )
    runner.learn(
        num_learning_iterations=cfg.agent.max_iterations, init_at_random_ep_len=True
    )
    env.close()

    # learn() saves model_{last_iter}.pt after the loop; last_iter = max_iterations-1.
    ckpt = log_dir / f"model_{cfg.agent.max_iterations - 1}.pt"
    lines += [
        f"[OK] trained {cfg.agent.max_iterations} iters; log_dir={log_dir}",
        f"final_checkpoint={ckpt} exists={ckpt.exists()}",
    ]
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)
Path(_OUT).write_text("\n".join(lines) + "\n", encoding="utf-8")
sim_app.close()
