"""Survival eval: IDR's `eval_compare` protocol, for a head-to-head robustness number.

Runs one episode horizon over N random spawns and, per env, freezes the gate count at
FIRST outcome -- a crash (termination) captures gates-until-crash, reaching the horizon
(truncation) captures full-episode gates. Reports mean gates, survival rate (fraction
that truncated without crashing), mean episode length, and peak gates (best single env)
-- the survival triple compares directly to IDR's `isaacracelab.eval_compare` (e.g. its
51 gates / 97% survival GPU racer). The sole headless race reporter.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab python -u -m \
        isaacflight.examples.race_eval task=race run_name=race_gf \
        play.num_envs=256 env.episode_length_s=12 --headless
"""

import argparse
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Survival eval (IDR protocol)")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402

from isaacflight.examples._builders import make_agent_cfg, make_env_cfg  # noqa: E402
from isaacflight.examples._config import load_run_cfg, log_dir_for  # noqa: E402
from isaacflight.lab.runner import LabVectorizedEnv  # noqa: E402

_OUT = "/tmp/isaacflight_race_eval.txt"  # noqa: S108  (pollable verdict mirror)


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
    raw = LabVectorizedEnv(env_cfg)
    env = RslRlVecEnvWrapper(raw)

    agent_cfg = make_agent_cfg(cfg, device=args.device)
    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
    runner.load(str(ckpt), load_optimizer=False)
    policy = runner.get_inference_policy(device=args.device)

    dev = args.device
    horizon = int(raw.max_episode_length)
    n = env.num_envs
    recorded = torch.zeros(n, dtype=torch.bool, device=dev)
    gates = torch.zeros(n, device=dev)
    steps = torch.full((n,), float(horizon), device=dev)
    survived = torch.zeros(n, dtype=torch.bool, device=dev)
    peak = 0.0  # best single-env gates in the rollout (the quick-check metric)

    obs = env.get_observations()
    for t in range(horizon):
        with torch.inference_mode():
            actions = policy(obs)
        obs, _rew, dones, extras = env.step(actions)
        gp = extras["gates_passed"].float()  # pre-reset gates at this step
        peak = max(peak, float(gp.max()))
        time_out = extras.get("time_outs", torch.zeros_like(dones)).bool()
        dones_b = dones.bool()
        first = dones_b & ~recorded  # this env's first outcome
        gates = torch.where(first, gp, gates)
        steps = torch.where(first, torch.full_like(steps, t + 1), steps)
        survived |= first & time_out  # first outcome was a truncation (no crash)
        recorded |= dones_b
        if bool(recorded.all()):
            break
    env.close()

    mean_gates = float(gates.mean())
    survival = float(survived.float().mean())
    mean_eplen = float(steps.mean())
    lines += [
        f"checkpoint={ckpt}",
        f"SURVIVAL EVAL (IDR eval_compare protocol): {n} spawns, horizon {horizon}",
        (
            f"mean_gates={mean_gates:.2f} survival={survival * 100:.1f}% "
            f"mean_ep_len={mean_eplen:.0f} peak_gates={peak:.0f}"
        ),
    ]
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)
Path(_OUT).write_text("\n".join(lines) + "\n", encoding="utf-8")
os._exit(1 if any("[FAIL]" in ln for ln in lines) else 0)  # 1 on crash, skip hang
