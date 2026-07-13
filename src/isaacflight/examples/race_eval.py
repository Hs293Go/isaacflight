"""[report|demo] Survival eval on IDR's `eval_compare` protocol -- and the RTX view.

Runs one episode horizon over N random spawns and, per env, freezes the gate count at
FIRST outcome -- a crash (termination) captures gates-until-crash, reaching the horizon
(truncation) captures full-episode gates. Reports mean gates, survival rate (fraction
that truncated without crashing), mean episode length, and peak gates (best single env)
-- the survival triple compares directly to IDR's `isaacracelab.eval_compare` (e.g. its
51 gates / 97% survival GPU racer).

ONE program, three outputs (watching and scoring are the same rollout):
  * headless (`--headless`)   -- the pure report, for CI and tables;
  * windowed (default)        -- the SAME rollout rendered live, gate frames drawn at
    every env (green start gate, racing-orange rest); scoring freezes at each env's
    first outcome as always, then the grid keeps flying respawned laps to the horizon
    for the show. Keep `play.num_envs` modest windowed (~16; hundreds hang the
    viewport). Close the window to stop -- the report prints over what flew;
  * `--dump race.npz`         -- geometry for the Isaac-free renderer
    (`scripts/viz_race.py race.npz media/race.gif`; docs/visualization.md).

The run's `run_cfg.yaml` sidecar (written by the trainer) recalls the task and
obs-normalization automatically -- `run_name` is all a sidecar'd run needs; explicit
flags still override, and runs older than the sidecar pass them as before.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab python -u -m \
        isaacflight.examples.race_eval run_name=race_gf \
        play.num_envs=256 env.episode_length_s=12 --headless
"""

import argparse
import math
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Survival eval (IDR protocol) + showcase")
parser.add_argument("--dump", default="", help="dump geometry .npz for viz_race")
parser.add_argument("--dump_envs", type=int, default=6, help="envs to record for viz")
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaacsim.core.utils.prims import define_prim, get_prim_at_path  # noqa: E402
from isaacsim.core.utils.stage import get_current_stage  # noqa: E402
import numpy as np  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402

from isaacflight.examples._builders import make_agent_cfg, make_env_cfg  # noqa: E402
from isaacflight.examples._config import (  # noqa: E402
    log_dir_for,
    recall_run_cfg,
    resolve_checkpoint,
)
from isaacflight.lab.runner import LabVectorizedEnv  # noqa: E402

_OUT = "/tmp/isaacflight_race_eval.txt"  # noqa: S108  (pollable verdict mirror)


def _require_race_task(cfg) -> None:
    """Refuse non-race runs (their obs/protocol make gate metrics meaningless)."""
    if cfg.task != "race":
        raise ValueError(
            f"run '{cfg.run_name}' was trained on task={cfg.task}; race_eval scores "
            "gate racing -- use that family's eval (e.g. slung_eval)"
        )


class _ShowcaseEnv(LabVectorizedEnv):
    """The eval env plus viewport furniture: visible (non-physical) gate frames.

    Furniture is spawned unconditionally -- a headless run never renders it and pays
    nothing; a windowed run gets the course drawn in. Frames are read from the LIVE
    task so they can never drift from the mission (ex race_demo).
    """

    def _setup_scene(self):
        super()._setup_scene()
        stage = get_current_stage()
        origins = self.scene.env_origins.detach().cpu().tolist()
        size = self.task.gate_size  # the pass-check window width, from the live task
        h = size / 2.0
        th = 0.06  # bar thickness
        span = size  # bars span the full window so corners meet at (+/-h, +/-h)
        # Frame in the local Y-Z plane (window normal = local +x): RaceTask's gate
        # normal is [cos yaw, sin yaw, 0], so the drone threads along local +x.
        bars = [  # (name, local offset, half-extents)
            ("t", (0, 0, h), (th, span, th)),
            ("b", (0, 0, -h), (th, span, th)),
            ("l", (0, -h, 0), (th, th, span)),
            ("r", (0, h, 0), (th, th, span)),
        ]
        gates = list(  # the LIVE task's course (env.track selects it), not a copy
            zip(
                self.task.gate_positions.tolist(),
                self.task.gate_yaws.tolist(),
                strict=True,
            )
        )
        for e, origin in enumerate(origins):
            for i, (gpos, gyaw) in enumerate(gates):
                path = f"/World/gates/env_{e}/gate_{i}"
                define_prim(path, "Xform")
                x = UsdGeom.Xformable(get_prim_at_path(path))
                x.AddTranslateOp().Set(
                    Gf.Vec3d(
                        origin[0] + gpos[0], origin[1] + gpos[1], origin[2] + gpos[2]
                    )
                )
                x.AddRotateZOp().Set(math.degrees(gyaw))  # local x -> gate normal
                color = (
                    Gf.Vec3f(0.15, 0.8, 0.2) if i == 0 else Gf.Vec3f(0.95, 0.45, 0.08)
                )
                for name, off, half in bars:
                    c = UsdGeom.Cube.Define(stage, f"{path}/{name}")
                    c.CreateSizeAttr(1.0)
                    c.CreateDisplayColorAttr([color])
                    cx = UsdGeom.Xformable(c)
                    cx.AddTranslateOp().Set(Gf.Vec3d(*off))
                    cx.AddScaleOp().Set(Gf.Vec3d(*half))


lines = []
try:
    cfg = recall_run_cfg(overrides)  # task/obs-norm recalled from run_cfg.yaml
    _require_race_task(cfg)
    log_dir = log_dir_for(cfg)
    ckpt = resolve_checkpoint(cfg)

    env_cfg = make_env_cfg(
        cfg, num_envs=cfg.play.num_envs, seed=cfg.play.seed, device=args.device
    )
    # Auto-frame the grid for a windowed run (the camera stays interactive);
    # harmless headless. Course centroid sits near (2, 2, 1.5) at each env origin.
    cols = math.ceil(math.sqrt(cfg.play.num_envs))
    reach = (cols - 1) / 2.0 * env_cfg.scene.env_spacing + 6.0
    env_cfg.viewer.eye = (2.0 - 1.2 * reach, 2.0 - 1.2 * reach, 0.9 * reach + 4.0)
    env_cfg.viewer.lookat = (2.0, 2.0, 1.5)
    raw = _ShowcaseEnv(env_cfg)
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
    scored = False  # all first outcomes recorded; afterwards a windowed run only flies
    closed_early = False
    for t in range(horizon):
        if not sim_app.is_running():  # window closed: report what actually flew
            closed_early = True
            break
        with torch.inference_mode():
            actions = policy(obs)
        obs, _rew, dones, extras = env.step(actions)
        if scored:  # protocol done -- the viewport keeps showing respawned laps
            continue
        gp = extras["gates_passed"].float()  # pre-reset gates at this step
        peak = max(peak, float(gp.max()))
        if (
            rec is not None
        ):  # env-local geometry of the first k envs (read_state is local)
            st = raw._vehicle.read_state()
            rec["pos"].append(st.position[:k].cpu().numpy())
            rec["quat"].append(st.attitude[:k].cpu().numpy())
            rec["gates"].append(gp[:k].cpu().numpy())
            rec["next_gate"].append(raw.task.target_gate[:k].cpu().numpy())
        time_out = extras.get("time_outs", torch.zeros_like(dones)).bool()
        dones_b = dones.bool()
        first = dones_b & ~recorded  # this env's first outcome
        gates = torch.where(first, gp, gates)
        steps = torch.where(first, torch.full_like(steps, t + 1), steps)
        survived |= first & time_out  # first outcome was a truncation (no crash)
        recorded |= dones_b
        if bool(recorded.all()):
            scored = True
            if args.headless:  # the report is complete; windowed keeps the show on
                break
    env.close()

    mean_gates = float(gates.mean())
    survival = float(survived.float().mean())
    mean_eplen = float(steps.mean())
    lines += [
        f"checkpoint={ckpt}",
    ]
    if closed_early and not scored:  # some envs never reached a first outcome
        unscored = int((~recorded).sum())
        lines.append(f"(window closed at step {t}/{horizon}; {unscored} envs unscored)")
    lines += [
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
            gate_pos=raw.task.gate_positions.cpu().numpy(),  # (G, 3) env-local centers
            gate_yaw=raw.task.gate_yaws.cpu().numpy(),  # (G,) gate facing yaw [rad]
            gate_size=float(raw.task.gate_size),  # window full-width [m]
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
