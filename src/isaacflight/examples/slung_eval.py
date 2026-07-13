"""[report] Head-to-head eval: the payload_track POLICY on the classical wind table.

Rolls a trained `payload_track` checkpoint over the SAME wind-condition grid as the
classical baseline (`examples.slung_track`: steady {0, 3, 6} m/s x gust {0, 1.5} m/s
x seeds) and computes the SAME truth-state metrics -- payload RMS/max with the
horizontal/vertical split, swing angle, tether tension -- plus survival, so the two
reports read row for row. Conditions are injected as a per-env `WindField`; a policy
trained with speed DR [0, 6] and gust 1.0 sees the 1.5 m/s gust rows as mild
extrapolation (reported, not hidden). Metrics freeze at an env's FIRST done (crash),
mirroring `race_eval`'s protocol; survival = reached the horizon.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab python -u -m \
        isaacflight.examples.slung_eval task=payload_track run_name=payload_v1
"""

import argparse
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="payload_track policy eval (wind table)")
parser.add_argument("--seeds", type=int, default=3, help="envs per wind condition")
parser.add_argument("--laps", type=int, default=2)
parser.add_argument("--out", default="/tmp/isaacflight_slung_eval.txt")  # noqa: S108
parser.add_argument("--dump", default="", help="dump geometry .npz for viz_slung")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()
# Headless-only reporter: the visual counterpart is a future slung demo.
args.headless = True

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
import torch  # noqa: E402

from isaacflight import WindCfg, WindField  # noqa: E402
from isaacflight.examples._builders import make_agent_cfg, make_env_cfg  # noqa: E402
from isaacflight.examples._config import load_run_cfg, resolve_checkpoint  # noqa: E402
from isaacflight.lab.runner import LabVectorizedEnv  # noqa: E402

_STEADY = (0.0, 3.0, 6.0)  # the classical table's wind grid (slung_track)
_GUST_STD = (0.0, 1.5)
_LAP_S = 8.0  # PayloadTrackTask default ring period


def _require_payload_task(cfg) -> None:
    """Refuse non-payload checkpoints (their obs/task make the table meaningless)."""
    if cfg.task != "payload_track":
        raise ValueError("slung_eval evaluates task=payload_track checkpoints")


lines = []
ok = False
try:
    cfg = load_run_cfg(overrides)
    _require_payload_task(cfg)
    ckpt = resolve_checkpoint(cfg)

    conds = [(s, g) for g in _GUST_STD for s in _STEADY]  # gust-major, table order
    n = len(conds) * args.seeds
    cfg.env.episode_length_s = args.laps * _LAP_S + 1.0  # truncate only past the run
    env_cfg = make_env_cfg(cfg, num_envs=n, seed=cfg.play.seed, device=args.device)
    raw = LabVectorizedEnv(env_cfg)
    env = RslRlVecEnvWrapper(raw)
    dev = args.device

    agent_cfg = make_agent_cfg(cfg, device=dev)
    from rsl_rl.runners import OnPolicyRunner

    runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=dev)
    runner.load(str(ckpt), load_optimizer=False)
    policy = runner.get_inference_policy(device=dev)

    # Inject the condition grid over whatever wind the run cfg built: env i flies
    # conds[i // seeds]. Mid-run resets keep each env's steady row (no DR range here).
    steady = torch.zeros(n, 3, device=dev)
    sigma = torch.zeros(n, device=dev)
    for i in range(n):
        sp, gs = conds[i // args.seeds]
        steady[i, 0] = sp
        sigma[i] = gs
    gen = torch.Generator(device=dev).manual_seed(int(cfg.play.seed))
    raw._wind = WindField(
        WindCfg(steady=steady, gust_std=sigma, gust_tau=1.0), n, dev, generator=gen
    )

    zeros = torch.zeros(n, device=dev)
    err_sq, err_h_sq, err_v_sq = zeros.clone(), zeros.clone(), zeros.clone()
    err_max, swing_sum, swing_max = zeros.clone(), zeros.clone(), zeros.clone()
    ten_sum, ten_sq, ten_max = zeros.clone(), zeros.clone(), zeros.clone()
    alive_steps = zeros.clone()
    recorded = torch.zeros(n, dtype=torch.bool, device=dev)
    survived = torch.zeros(n, dtype=torch.bool, device=dev)
    # Optional geometry recording (viz_slung.py): the first seed of each condition,
    # recorded every step (a crashed env keeps recording its respawn -- survival is
    # what the table reports; the picture stays honest to what flew).
    rec_ids = torch.arange(0, n, args.seeds, device=dev) if args.dump else None
    rec_p: list[torch.Tensor] = []
    rec_d: list[torch.Tensor] = []
    rec_e: list[torch.Tensor] = []

    horizon = int(raw.max_episode_length)
    obs = env.get_observations()
    for _t in range(horizon):
        with torch.inference_mode():
            actions = policy(obs)
        obs, _rew, dones, extras = env.step(actions)
        dones_b = dones.bool()
        # Truth-state metrics, AFTER the step: done envs were already reset, so only
        # accumulate for envs that are still on their first episode this step.
        mask = ~recorded & ~dones_b
        s = raw._vehicle.read_state()
        ref_pos, _ref_vel = raw.task._ref()
        err = s.payload_position - ref_pos
        en = err.norm(dim=-1)
        cable = s.position - s.payload_position
        cosang = (cable[:, 2] / cable.norm(dim=-1).clamp(min=1e-9)).clamp(-1.0, 1.0)
        swing = torch.acos(cosang)
        tension = raw._vehicle.tension()
        if rec_ids is not None:
            rec_p.append(s.payload_position[rec_ids].cpu())
            rec_d.append(s.position[rec_ids].cpu())
            rec_e.append(en[rec_ids].cpu())
        fm = mask.float()
        err_sq += fm * err.pow(2).sum(dim=-1)
        err_h_sq += fm * err[:, :2].pow(2).sum(dim=-1)
        err_v_sq += fm * err[:, 2].pow(2)
        err_max = torch.where(mask, torch.maximum(err_max, en), err_max)
        swing_sum += fm * swing
        swing_max = torch.where(mask, torch.maximum(swing_max, swing), swing_max)
        ten_sum += fm * tension
        ten_sq += fm * tension.pow(2)
        ten_max = torch.where(mask, torch.maximum(ten_max, tension), ten_max)
        alive_steps += fm
        # First-outcome bookkeeping (race_eval protocol): truncation = survived.
        time_out = extras.get("time_outs", torch.zeros_like(dones)).bool()
        first = dones_b & ~recorded
        survived |= first & time_out
        recorded |= dones_b
        if bool(recorded.all()):
            break

    steps = alive_steps.clamp(min=1.0)
    per_env = {
        "rms": (err_sq / steps).sqrt(),
        "rms_h": (err_h_sq / steps).sqrt(),
        "rms_v": (err_v_sq / steps).sqrt(),
        "err_max": err_max,
        "swing_mean": swing_sum / steps,
        "swing_max": swing_max,
        "tension_mean": ten_sum / steps,
        "tension_std": (ten_sq / steps - (ten_sum / steps).pow(2)).clamp(min=0).sqrt(),
        "tension_max": ten_max,
        "survived": survived.float(),
    }
    view = {k: v.view(len(conds), args.seeds) for k, v in per_env.items()}
    lines += [
        f"checkpoint={ckpt}",
        (
            f"policy on the classical wind table ({args.seeds} seeds/cond, "
            f"{args.laps} laps, horizon {horizon})"
        ),
        (
            "steady gust |  rms   max   horiz  vert | swing avg/max | "
            "tension avg+/-sd max | surv"
        ),
    ]
    for i, (sp, gs) in enumerate(conds):
        deg = 57.2958
        lines.append(
            f"{sp:6.1f} {gs:4.1f} | {float(view['rms'][i].mean()):5.3f} "
            f"{float(view['err_max'][i].max()):5.3f} "
            f"{float(view['rms_h'][i].mean()):5.3f} "
            f"{float(view['rms_v'][i].mean()):5.3f} | "
            f"{float(view['swing_mean'][i].mean()) * deg:5.1f} "
            f"{float(view['swing_max'][i].max()) * deg:5.1f} | "
            f"{float(view['tension_mean'][i].mean()):5.2f}+/-"
            f"{float(view['tension_std'][i].mean()):4.2f} "
            f"{float(view['tension_max'][i].max()):5.2f} | "
            f"{float(view['survived'][i].mean()) * 100:3.0f}%"
        )
    finite = bool(torch.isfinite(per_env["rms"]).all())
    no_wind_rms = float(view["rms"][0].mean())
    no_wind_surv = float(view["survived"][0].mean())
    ok = finite and no_wind_surv >= 1.0 - 1e-9 and no_wind_rms < 0.2
    lines.append(
        f"[{'OK' if ok else 'FAIL'}] finite={finite} no-wind rms={no_wind_rms:.3f} "
        f"surv={no_wind_surv * 100:.0f}% (same gate as the classical baseline)"
    )
    if rec_ids is not None:  # the shared slung dump schema (scripts/viz_slung.py)
        import numpy as np

        steps_rec = len(rec_p)
        np.savez(
            args.dump,
            ts=torch.arange(steps_rec).numpy() * float(env_cfg.sim.dt),
            payload=torch.stack(rec_p).numpy(),  # (T, C, 3) env-local ENU
            drone=torch.stack(rec_d).numpy(),
            err=torch.stack(rec_e).numpy(),  # (T, C) |payload - ref|
            conds=torch.tensor(conds).numpy(),
            radius=raw.task._R,
            alt=raw.task._h,
            dt=float(env_cfg.sim.dt),
            rms=view["rms"].mean(dim=1).cpu().numpy(),  # full-batch caption metrics
            survival=view["survived"].mean(dim=1).cpu().numpy(),
            source="RL policy",
        )
        lines.append(f"dumped slung geometry ({len(conds)} envs) -> {args.dump}")
    env.close()
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)
Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
os._exit(0 if ok else 1)  # exit code = verdict; skip Isaac's hanging close()
