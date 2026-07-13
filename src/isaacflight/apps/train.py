"""isaacflight-train: ONE packaged trainer for ANY task on the kernel contract.

PPO over `LabVectorizedEnv` via rsl_rl, task-agnostic by construction -- the Task
contract owns obs/reward/done, so the per-task half lives in the evals
(`examples.race_eval`, `examples.slung_eval`). `task=` resolves three ways
(`examples._tasks`): a builtin name (`race` default | `payload_track`), an explicit
`module:attr` import path to any `(num_envs, device) -> Task` callable, or a bare
name discovered as `<task_dir>/<name>.py` exposing `make` (default `tasks/`, scanned
relative to your CWD -- so a downstream project trains its own tasks with this exact
command).

Config: launcher flags (`--device`, ...) are argparse; everything else is a dotted
`key=value` override over `_config.RunCfg`. Checkpoints land in
`train_out/<run_name>/`; `agent.resume=<model_N.pt>` continues a run (model +
optimizer + obs-norm restore). The verdict is mirrored to a result file before
`sim_app.close()` (which can hang), so completion is pollable. Headless-only:
training never needs a viewport. Run unbuffered (`python -u` / the console script)
-- Isaac's hard exit discards buffered stdout.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        isaacflight-train task=payload_track env.num_envs=4096
    # equivalently: python -u -m isaacflight.apps.train ...
"""

import argparse
from pathlib import Path

_OUT = "/tmp/isaacflight_train.txt"  # noqa: S108  (pollable verdict mirror)


def main() -> None:
    """Parse launcher flags + dotted overrides, boot Isaac, train, mirror a verdict."""
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(
        description="Train a PPO policy (task=race|payload_track|module:attr|<dir>)"
    )
    AppLauncher.add_app_launcher_args(parser)
    args, overrides = parser.parse_known_args()  # overrides: dotted key=value pairs
    # Headless-only trainer: a windowed run renders every one of the thousands of
    # envs each step (infeasible -- it hangs), and training never needs the viewport.
    args.headless = True

    app_launcher = AppLauncher(args)
    sim_app = app_launcher.app

    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from omegaconf import OmegaConf
    from rsl_rl.runners import OnPolicyRunner

    from isaacflight.examples._builders import make_agent_cfg, make_env_cfg
    from isaacflight.examples._config import load_run_cfg, log_dir_for
    from isaacflight.lab.runner import LabVectorizedEnv

    lines = []
    try:
        cfg = load_run_cfg(overrides)
        env_cfg = make_env_cfg(
            cfg, num_envs=cfg.env.num_envs, seed=cfg.agent.seed, device=args.device
        )
        env = RslRlVecEnvWrapper(LabVectorizedEnv(env_cfg))  # -> rsl_rl VecEnv
        agent_cfg = make_agent_cfg(cfg, device=args.device)

        log_dir = log_dir_for(cfg)
        # The recall sidecar: evals pointed at this run_name recover the task,
        # obs-normalization, and env knobs automatically (examples._config).
        log_dir.mkdir(parents=True, exist_ok=True)
        OmegaConf.save(cfg, log_dir / "run_cfg.yaml")
        print(
            f"[train] task={cfg.task} num_envs={cfg.env.num_envs} "
            f"iters={cfg.agent.max_iterations} device={args.device} "
            f"log_dir={log_dir}",
            flush=True,
        )
        runner = OnPolicyRunner(
            env, agent_cfg.to_dict(), log_dir=str(log_dir), device=args.device
        )
        if cfg.agent.resume:  # first-class resume: model + optimizer + obs-norm
            runner.load(cfg.agent.resume)
            print(f"[train] resumed from {cfg.agent.resume}", flush=True)
        runner.learn(
            num_learning_iterations=cfg.agent.max_iterations,
            init_at_random_ep_len=True,
        )
        env.close()

        # learn() saves model_{it}.pt as it goes; report the NEWEST by iteration
        # index (a resumed run continues numbering, so it isn't max_iterations - 1).
        cks = sorted(
            log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])
        )
        ckpt = cks[-1] if cks else None
        lines += [
            f"[OK] trained {cfg.agent.max_iterations} iters; log_dir={log_dir}",
            f"final_checkpoint={ckpt} exists={ckpt is not None and ckpt.exists()}",
        ]
    except Exception as e:
        import traceback

        lines += ["[FAIL] " + repr(e), traceback.format_exc()]

    print("\n".join(lines), flush=True)
    Path(_OUT).write_text("\n".join(lines) + "\n", encoding="utf-8")
    sim_app.close()


if __name__ == "__main__":
    main()
