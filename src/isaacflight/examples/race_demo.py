"""Windowed GPU-parallel racing showcase: many drones fly the gate course at once.

The *visual* counterpart to the headless `race_train`/`race_eval` racing
runs: it loads a trained race policy and flies a whole grid of parallel envs through
the course
in a rendered viewport, with the gate windows drawn in (the vectorized env carries the
gates only as abstract positions -- this demo spawns visible frames so you can watch the
drones thread them). Run it WITHOUT ``--headless`` to actually see it; close the window
to stop. This is a presentation layer over the `RaceTask` env -- no new physics.

Needs a trained race checkpoint (rsl_rl ``model_*.pt``); point ``run_name`` at a run
trained with ``task=race`` (see `race_train`). Example:

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -m isaacflight.examples.race_demo run_name=race --envs 16
"""

import argparse
import math

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Windowed parallel racing showcase")
parser.add_argument("--envs", type=int, default=16, help="number of parallel racers")
parser.add_argument(
    "--spacing", type=float, default=6.0, help="grid spacing between env courses [m]"
)
parser.add_argument(
    "--max_steps", type=int, default=20000, help="stop after N steps (or close window)"
)
parser.add_argument(  # camera override for close-ups (default: auto-frame the grid)
    "--eye", type=float, nargs=3, default=None, help="viewer eye x y z [m]"
)
parser.add_argument(
    "--lookat", type=float, nargs=3, default=None, help="viewer look-at x y z [m]"
)
AppLauncher.add_app_launcher_args(parser)
args, overrides = parser.parse_known_args()  # overrides: dotted key=value for OmegaConf

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper  # noqa: E402
from isaacsim.core.utils.prims import define_prim, get_prim_at_path  # noqa: E402
from isaacsim.core.utils.stage import get_current_stage  # noqa: E402
from pxr import Gf, UsdGeom  # noqa: E402
from rsl_rl.runners import OnPolicyRunner  # noqa: E402
import torch  # noqa: E402

from isaacflight.examples._builders import make_agent_cfg, make_env_cfg  # noqa: E402
from isaacflight.examples._config import (  # noqa: E402
    load_run_cfg,
    resolve_checkpoint,
)
from isaacflight.lab.runner import LabVectorizedEnv  # noqa: E402


class RaceShowcaseEnv(LabVectorizedEnv):
    """`LabVectorizedEnv` plus visible (non-physical) gate frames, for the viewport."""

    def _setup_scene(self):
        """Build the normal scene, then draw the race gates around every env."""
        super()._setup_scene()
        self._spawn_gate_frames()

    def _spawn_gate_frames(self):
        """Spawn a square frame at each env's gates so the parallel courses are visible.

        The `RaceTask` course is env-local, so place the default diamond's gates at
        every env origin. Visual-only (4 thin `Cube` bars per gate, no collider): green
        = gate 0 (start), the rest racing-orange. Mirrors `isaacrace.env._spawn_gates`.
        """
        stage = get_current_stage()
        origins = self.scene.env_origins.detach().cpu().tolist()
        size = self.task.gate_size  # the pass-check window width, from the live task
        h = size / 2.0
        th = 0.06  # bar thickness
        span = size  # bars span the full window so corners meet at (+/-h, +/-h)
        # Frame in the local Y-Z plane (window normal = local +x). RaceTask's gate
        # normal is [cos yaw, sin yaw, 0] = RotateZ(yaw)*x_hat, so the drone threads
        # along local +x -- unlike isaacrace, whose frame normal is local +y.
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


try:
    # Force the racing task (the gate frames are the RaceTask diamond) and default the
    # run to a race checkpoint unless the caller pointed run_name elsewhere.
    if not any(o.startswith("run_name=") for o in overrides):
        overrides.append("run_name=race")
    overrides = [o for o in overrides if not o.startswith("task=")] + ["task=race"]
    cfg = load_run_cfg(overrides)
    ckpt = resolve_checkpoint(cfg)

    env_cfg = make_env_cfg(
        cfg, num_envs=args.envs, seed=cfg.play.seed, device=args.device
    )
    env_cfg.scene.env_spacing = args.spacing
    # Frame the grid from an elevated -x/-y corner (course centroid ~ (2, 2, 1.5)).
    cols = math.ceil(math.sqrt(args.envs))
    reach = (cols - 1) / 2.0 * args.spacing + 6.0
    env_cfg.viewer.eye = (2.0 - 1.2 * reach, 2.0 - 1.2 * reach, 0.9 * reach + 4.0)
    env_cfg.viewer.lookat = (2.0, 2.0, 1.5)
    if args.eye is not None:  # explicit close-up framing beats the auto grid shot
        env_cfg.viewer.eye = tuple(args.eye)
    if args.lookat is not None:
        env_cfg.viewer.lookat = tuple(args.lookat)

    demo_env = RaceShowcaseEnv(env_cfg)
    env = RslRlVecEnvWrapper(demo_env)
    runner = OnPolicyRunner(
        env,
        make_agent_cfg(cfg, device=args.device).to_dict(),
        log_dir=None,
        device=args.device,
    )
    runner.load(str(ckpt), load_optimizer=False)
    policy = runner.get_inference_policy(device=args.device)

    print(
        f"[race_demo] {args.envs} racers, spacing {args.spacing} m, checkpoint={ckpt}\n"
        f"[race_demo] windowed={not args.headless} -- close the window to stop",
        flush=True,
    )
    obs = env.get_observations()
    dt = env_cfg.sim.dt
    peak = 0.0
    for step in range(args.max_steps):
        if not sim_app.is_running():
            break
        with torch.inference_mode():
            actions = policy(obs)
        obs, _rew, _dones, extras = env.step(actions)
        gp = extras.get("gates_passed")
        if gp is not None:
            peak = max(peak, float(gp.max()))
        if step % 200 == 0:  # light heartbeat, not per-step spam
            print(f"[race_demo] t={step * dt:6.1f}s  peak_gates={peak:.0f}", flush=True)
    env.close()
except Exception as e:
    import traceback

    print("[race_demo] [FAIL] " + repr(e) + "\n" + traceback.format_exc(), flush=True)

sim_app.close()
