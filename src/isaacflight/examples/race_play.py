"""Roll out a trained hover policy and report whether it actually holds the target.

The verification counterpart to `examples/race_train.py`: loads the latest rsl_rl
checkpoint, runs the deterministic inference policy on a fresh batch of envs, and
reports the mean
distance / z-error to the target over the rollout. Mean over ALL envs and ALL steps
(incl. the spawn transient) -- not a cherry-picked best rollout. Pairs with
`classical_nav.py`'s held verdict, but for the learned policy instead of the PD backend.

Config matches `race_train.py`: launcher flags are argparse, everything else is a dotted
`key=value` override over `_config.RunCfg`. Point it at a run with `run_name=...`:

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -u -m isaacflight.examples.race_play run_name=hover_shaped --headless
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Roll out a trained hover policy")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()  # overrides: dotted key=value for OmegaConf

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402

from isaacflight.examples._builders import make_agent_cfg, make_env_cfg  # noqa: E402
from isaacflight.examples._config import load_run_cfg, log_dir_for  # noqa: E402
from isaacflight.lab.runner import LabVectorizedEnv  # noqa: E402

_OUT = "/tmp/isaacflight_race_play.txt"  # noqa: S108  (pollable verdict mirror)


def _latest_ckpt(log_dir: Path) -> Path:
    """Newest model_*.pt under log_dir (by iteration index)."""
    cks = sorted(log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not cks:
        raise FileNotFoundError(f"no model_*.pt under {log_dir}")
    return cks[-1]


lines = []
try:
    cfg = load_run_cfg(overrides)
    log_dir = log_dir_for(cfg)
    ckpt = Path(cfg.play.checkpoint) if cfg.play.checkpoint else _latest_ckpt(log_dir)

    env_cfg = make_env_cfg(
        cfg, num_envs=cfg.play.num_envs, seed=cfg.play.seed, device=args.device
    )
    env = RslRlVecEnvWrapper(LabVectorizedEnv(env_cfg))

    # Rebuild the runner (no log_dir -> no writer) just to host + load the policy.
    agent_cfg = make_agent_cfg(cfg, device=args.device)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(ckpt), load_optimizer=False)
    policy = runner.get_inference_policy(device=args.device)

    obs = env.get_observations()  # rsl_rl 3.0 wrapper returns a TensorDict
    rew_sum = dist_sum = zerr_sum = gates_sum = 0.0
    peak_gates = 0.0
    finite = True
    for _ in range(cfg.play.steps):
        with torch.inference_mode():
            actions = policy(obs)
        obs, rew, _dones, extras = env.step(actions)
        rew_sum += float(rew.mean())
        finite = finite and bool(torch.isfinite(rew).all())
        if cfg.task in {"race", "idr"}:
            gp = extras["gates_passed"]  # (n,) per-env gates passed this episode
            peak_gates = max(peak_gates, float(gp.max()))
            gates_sum += float(gp.mean())
        else:
            rel = obs["policy"][:, 0:3]  # HoverTask obs[:, 0:3] = target - position
            dist_sum += float(torch.linalg.norm(rel, dim=-1).mean())
            zerr_sum += float(rel[:, 2].abs().mean())
    env.close()

    mean_rew = rew_sum / cfg.play.steps
    lines += [
        f"checkpoint={ckpt}",
        f"task={cfg.task} rollout steps={cfg.play.steps} num_envs={cfg.play.num_envs}",
    ]
    if cfg.task in {"race", "idr"}:
        # Headline racing metric: most gates any env cleared in a single episode.
        ok = finite and peak_gates >= 1.0
        lines += [
            (
                f"mean_reward={mean_rew:+.3f} peak_gates={peak_gates:.0f} "
                f"mean_gates={gates_sum / cfg.play.steps:.2f}"
            ),
            f"[{'OK' if ok else 'FAIL'}] finite={finite} peak={peak_gates:.0f}",
        ]
    else:
        mean_dist = dist_sum / cfg.play.steps
        mean_zerr = zerr_sum / cfg.play.steps
        tol = cfg.play.held_tol
        held = mean_dist < tol
        ok = finite and held
        lines += [
            (
                f"mean_reward={mean_rew:+.3f} mean_dist={mean_dist:.3f} m "
                f"mean_z_err={mean_zerr:.3f} m"
            ),
            f"[{'OK' if ok else 'FAIL'}] finite={finite} held(<{tol}m)={held}",
        ]
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)
Path(_OUT).write_text("\n".join(lines) + "\n", encoding="utf-8")
sim_app.close()
