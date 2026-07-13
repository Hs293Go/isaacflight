"""[report|demo] payload_track policy: the wind-table eval IS the RTX showcase.

Rolls a trained `payload_track` checkpoint over the SAME wind-condition grid as the
classical baseline (`examples.slung_track`: steady {0, 3, 6} m/s x gust {0, 1.5} m/s
x seeds) and computes the SAME truth-state metrics -- payload RMS/max with the
horizontal/vertical split, swing angle, tether tension -- plus survival, so the two
reports read row for row. Conditions are injected as a per-env `WindField`; metrics
freeze at an env's FIRST done (crash), mirroring `race_eval`'s protocol; survival =
reached the horizon.

ONE program, three outputs (watching and scoring are the same rollout):
  * headless (`--headless`) -- the pure report, for CI and tables;
  * windowed (default)      -- the SAME rollout rendered live: each env's reference
    ring drawn in racing-orange, the payload painted crimson, one wind climate per
    row of the grid (calm on one side, 6 m/s + gusts on the other); close the window
    to stop early -- the table still prints over what actually flew;
  * `--dump out.npz`         -- geometry for the Isaac-free post-hoc renderer,
    `scripts/viz_slung.py` (the record -> render split; one schema with slung_track).

The run's `run_cfg.yaml` sidecar (written by the trainer) recalls the task and
obs-normalization automatically -- `run_name` is all a sidecar'd run needs; explicit
flags still override, and runs older than the sidecar pass them as before.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab python -u -m \
        isaacflight.examples.slung_eval run_name=payload \
        --seeds 1   # 6 rigs, one per climate, windowed
"""

import argparse
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="payload_track policy eval + showcase")
parser.add_argument("--seeds", type=int, default=3, help="envs per wind condition")
parser.add_argument("--laps", type=int, default=2)
parser.add_argument("--out", default="/tmp/isaacflight_slung_eval.txt")  # noqa: S108
parser.add_argument("--dump", default="", help="dump geometry .npz for viz_slung")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaacsim.core.utils.prims import define_prim, get_prim_at_path  # noqa: E402
from isaacsim.core.utils.stage import get_current_stage  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402
import torch  # noqa: E402

from isaacflight import WindCfg, WindField  # noqa: E402
from isaacflight.examples._builders import make_agent_cfg, make_env_cfg  # noqa: E402
from isaacflight.examples._config import (  # noqa: E402
    recall_run_cfg,
    resolve_checkpoint,
)
from isaacflight.lab.runner import LabVectorizedEnv  # noqa: E402

_STEADY = (0.0, 3.0, 6.0)  # the classical table's wind grid (slung_track)
_GUST_STD = (0.0, 1.5)
_LAP_S = 8.0  # PayloadTrackTask default ring period
_RING_SEGS = 48  # marker spheres per reference ring (viewport furniture)


class _ShowcaseEnv(LabVectorizedEnv):
    """The eval env plus viewport furniture: reference rings + a crimson load.

    Furniture is visual-only and spawned unconditionally -- a headless run never
    renders it and pays nothing; a windowed run gets the mission drawn in.
    """

    def _setup_scene(self):
        super()._setup_scene()
        # Crimson payload on the env_0 template; the clones inherit the colour.
        geom = get_prim_at_path("/World/envs/env_0/Robot/payload/geom")
        if geom is not None and geom.IsValid():
            UsdGeom.Cube(geom).CreateDisplayColorAttr([Gf.Vec3f(0.86, 0.08, 0.24)])
        # A racing-orange marker ring per env: the PAYLOAD's reference path, read
        # from the live task so the furniture can never drift from the mission.
        stage = get_current_stage()
        radius, alt = self.task._R, self.task._h
        color = Gf.Vec3f(0.95, 0.45, 0.08)
        for e, origin in enumerate(self.scene.env_origins.detach().cpu().tolist()):
            path = f"/World/rings/env_{e}"
            define_prim(path, "Xform")
            x = UsdGeom.Xformable(get_prim_at_path(path))
            x.AddTranslateOp().Set(Gf.Vec3d(origin[0], origin[1], origin[2] + alt))
            for i in range(_RING_SEGS):
                a = 2.0 * math.pi * i / _RING_SEGS
                s = UsdGeom.Sphere.Define(stage, f"{path}/m{i}")
                s.CreateRadiusAttr(0.025)
                s.CreateDisplayColorAttr([color])
                UsdGeom.Xformable(s).AddTranslateOp().Set(
                    Gf.Vec3d(radius * math.cos(a), radius * math.sin(a), 0.0)
                )


def _require_payload_task(cfg) -> None:
    """Refuse non-payload runs (their obs/task make the wind table meaningless)."""
    if cfg.task != "payload_track":
        raise ValueError(
            f"run '{cfg.run_name}' was trained on task={cfg.task}; slung_eval scores "
            "payload tracking -- use that family's eval (e.g. race_eval)"
        )


lines = []
ok = False
try:
    cfg = recall_run_cfg(overrides)  # task/obs-norm recalled from run_cfg.yaml
    _require_payload_task(cfg)
    ckpt = resolve_checkpoint(cfg)

    conds = [(s, g) for g in _GUST_STD for s in _STEADY]  # gust-major, table order
    n = len(conds) * args.seeds
    cfg.env.episode_length_s = args.laps * _LAP_S + 1.0  # truncate only past the run
    env_cfg = make_env_cfg(cfg, num_envs=n, seed=cfg.play.seed, device=args.device)
    # Auto-frame the grid for a windowed run (the viewport camera stays interactive);
    # harmless headless. Rings sit at the env origins, at ~1 m altitude.
    cols = math.ceil(math.sqrt(n))
    reach = (cols - 1) / 2.0 * env_cfg.scene.env_spacing + 5.0
    env_cfg.viewer.eye = (-1.1 * reach, -1.1 * reach, 0.8 * reach + 3.0)
    env_cfg.viewer.lookat = (0.0, 0.0, 1.2)
    raw = _ShowcaseEnv(env_cfg)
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
    flown = 0  # steps actually rolled (a windowed run may be closed early)
    closed_early = False
    for _t in range(horizon):
        if not sim_app.is_running():  # window closed: report what actually flew
            closed_early = True
            break
        flown = _t + 1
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
    ]
    if closed_early:  # windowed run closed by the user: the table covers what flew
        lines.append(f"(window closed at step {flown}/{horizon}; partial table)")
    lines += [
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
