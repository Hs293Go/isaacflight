"""[report] Hover eval: survival + hold error, with obs-source cross-testing.

Rolls the newest checkpoint of a hover run over N random spawns for one episode
horizon and reports the deploy-lane triple: survival (fraction whose first outcome
is the horizon, not a crash), hold RMS (true distance to the target over the last
half of the horizon, pre-first-outcome steps only), and worst-case error. The run's
`run_cfg.yaml` sidecar recalls the task / obs-normalization / env knobs; explicit
CLI overrides still win -- which is exactly how the honesty 2x2 is produced:

    # trained-on-eskf, evaluated on truth (one off-diagonal cell):
    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab python -u -m \
        isaacflight.examples.hover_eval run_name=hover_eskf env.obs_source=truth \
        play.num_envs=256 --headless
"""

import argparse
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Hover survival + hold-error eval")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402

from isaacflight.examples._builders import make_agent_cfg, make_env_cfg  # noqa: E402
from isaacflight.examples._config import (  # noqa: E402
    recall_run_cfg,
    resolve_checkpoint,
)
from isaacflight.lab.runner import LabVectorizedEnv  # noqa: E402

_OUT = "/tmp/isaacflight_hover_eval.txt"  # noqa: S108  (pollable verdict mirror)


def _require_hover_task(cfg) -> None:
    """Refuse non-hover runs (their obs/protocol make hold metrics meaningless)."""
    if cfg.task != "hover":
        raise ValueError(
            f"run '{cfg.run_name}' was trained on task={cfg.task}; hover_eval scores "
            "position holding -- use that family's eval"
        )


lines = []
try:
    cfg = recall_run_cfg(overrides)  # task/obs-norm recalled from run_cfg.yaml
    _require_hover_task(cfg)
    ckpt = resolve_checkpoint(cfg)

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
    half = horizon // 2  # hold error scores the settled second half
    n = env.num_envs
    target = raw.task._target
    recorded = torch.zeros(n, dtype=torch.bool, device=dev)
    survived = torch.zeros(n, dtype=torch.bool, device=dev)
    err_sq = torch.zeros(n, device=dev)
    err_n = torch.zeros(n, device=dev)
    err_peak = torch.zeros(n, device=dev)

    obs = env.get_observations()
    for t in range(horizon):
        with torch.inference_mode():
            actions = policy(obs)
        obs, _rew, dones, extras = env.step(actions)
        # TRUE hold error (the estimator may be the obs source; the score is truth),
        # pre-first-outcome steps only -- respawned laps must not pollute the score.
        st = raw._vehicle.read_state()
        err = torch.linalg.norm(st.position - target, dim=-1)
        alive = ~recorded
        if t >= half:
            err_sq += torch.where(alive, err.square(), torch.zeros_like(err))
            err_n += alive.float()
        err_peak = torch.where(alive, torch.maximum(err_peak, err), err_peak)
        time_out = extras.get("time_outs", torch.zeros_like(dones)).bool()
        first = dones.bool() & ~recorded
        survived |= first & time_out  # first outcome was the horizon, not a crash
        recorded |= dones.bool()
        if bool(recorded.all()):
            break
    env.close()

    scored = err_n > 0  # envs alive into the second half
    rms = torch.sqrt(err_sq[scored] / err_n[scored])
    survival = float(survived.float().mean())
    lines += [
        f"checkpoint={ckpt}",
        (
            f"eval env: obs_source={cfg.env.obs_source} action_mode="
            f"{cfg.env.action_mode} latency=[{cfg.env.latency_lo},"
            f"{cfg.env.latency_hi}] plant={cfg.env.plant or 'spec'}"
        ),
        f"HOVER EVAL: {n} spawns, horizon {horizon}",
        (
            f"survival={survival * 100:.1f}% hold_rms={float(rms.mean()):.3f} m "
            f"(worst-env {float(rms.max()):.3f}) peak_err={float(err_peak.max()):.2f} m"
            if bool(scored.any())
            else f"survival={survival * 100:.1f}% (no env survived to the scored half)"
        ),
    ]
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)
Path(_OUT).write_text("\n".join(lines) + "\n", encoding="utf-8")
os._exit(1 if any("[FAIL]" in ln for ln in lines) else 0)  # 1 on crash, skip hang
