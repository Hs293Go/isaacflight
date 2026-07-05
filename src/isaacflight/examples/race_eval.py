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

Add ``--dump race.npz`` to record geometry, then render it Isaac-free into the headline
GIF (the shared visualization grammar, docs/visualization.md):

    env -u PYTHONPATH uv run python scripts/viz_race.py race.npz media/race.gif
"""

import argparse
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Survival eval (IDR protocol)")
parser.add_argument("--dump", default="", help="dump geometry .npz for viz_race")
parser.add_argument("--dump_envs", type=int, default=6, help="envs to record for viz")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
import numpy as np  # noqa: E402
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

    # Optional geometry recording for viz_race.py (Isaac-free). Off by default; the
    # reported metrics below use only the public `extras`, never this diagnostic dump.
    k = min(args.dump_envs, n)
    rec = {x: [] for x in ("pos", "quat", "gates", "next_gate")} if args.dump else None

    obs = env.get_observations()
    for t in range(horizon):
        with torch.inference_mode():
            actions = policy(obs)
        obs, _rew, dones, extras = env.step(actions)
        gp = extras["gates_passed"].float()  # pre-reset gates at this step
        peak = max(peak, float(gp.max()))
        if (
            rec is not None
        ):  # env-local geometry of the first k envs (read_state is local)
            st = raw._vehicle.read_state()
            rec["pos"].append(st.position[:k].cpu().numpy())
            rec["quat"].append(st.attitude[:k].cpu().numpy())
            rec["gates"].append(gp[:k].cpu().numpy())
            rec["next_gate"].append(raw._task._target_gate[:k].cpu().numpy())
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
    if rec is not None:  # geometry + authoritative full-batch caption metrics -> .npz
        np.savez(
            args.dump,
            pos=np.stack(rec["pos"]),  # (T, k, 3) env-local ENU
            quat=np.stack(rec["quat"]),  # (T, k, 4) xyzw
            gates=np.stack(rec["gates"]),  # (T, k) cumulative gates passed
            next_gate=np.stack(rec["next_gate"]),  # (T, k) index of the chased gate
            gate_pos=raw._task._gate_pos.cpu().numpy(),  # (G, 3) env-local gate centers
            gate_yaw=raw._task._gate_yaw.cpu().numpy(),  # (G,) gate facing yaw [rad]
            gate_size=float(raw._task._gate_size),  # window full-width [m]
            dt=float(env_cfg.sim.dt),
            mean_gates=mean_gates,  # full-batch caption metrics (match the reporter)
            survival=survival * 100.0,
            peak=peak,
        )
        lines.append(f"dumped race geometry ({k} envs) -> {args.dump}")
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)
Path(_OUT).write_text("\n".join(lines) + "\n", encoding="utf-8")
os._exit(1 if any("[FAIL]" in ln for ln in lines) else 0)  # 1 on crash, skip hang
