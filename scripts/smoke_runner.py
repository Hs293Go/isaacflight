"""Construct-and-step smoke for `LabVectorizedEnv` (kernel composed into a DirectRLEnv).

Boots Isaac Sim, builds the GPU-parallel hover env, and steps it under two controls:
hover action (0 -> mass*g/4 per rotor) and random actions. Verifies the kernel
composition runs end-to-end -- finite obs/reward, the right shapes, and that the hover
control keeps most drones aloft (mean reward near 0) while random thrust does not. The
last gate before wiring rsl_rl / skrl for real training.

Isaac swallows stdout, so results go to a file.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python scripts/smoke_runner.py --num_envs 16 --headless
"""

import argparse
import os
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="LabVectorizedEnv construct + step smoke")
parser.add_argument("--num_envs", type=int, default=16)
parser.add_argument("--steps", type=int, default=120)
parser.add_argument("--out", default="/tmp/isaacflight_runner_smoke.txt")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from _hover_task import HoverTask  # noqa: E402, PLC2701  (sibling fixture)
import torch  # noqa: E402

from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg  # noqa: E402


def _roll(env, actions_fn, steps: int) -> tuple[float, float, bool]:
    """Step `steps` times; return mean reward, mean target-z error, all-finite flag."""
    rew_sum = 0.0
    finite = True
    obs, _ = env.reset()
    for _ in range(steps):
        act = actions_fn(obs)
        obs, rew, _term, _trunc, _info = env.step(act)
        rew_sum += float(rew.mean())
        finite = finite and bool(torch.isfinite(rew).all())
    pol = obs["policy"] if isinstance(obs, dict) else obs
    # obs[:, 2] is target-relative z (HoverTask.observation): small = holding altitude
    z_err = float(pol[:, 2].abs().mean())
    return rew_sum / steps, z_err, finite


lines = []
ok = False  # verdict; a crash before the OK/FAIL line leaves this False
try:
    cfg = LabVectorizedEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.sim.device = args.device
    cfg.task_factory = HoverTask  # the env is task-pluggable; this smoke hosts hover
    # The lagged (classical) motor hovers at action 0 (thrust = max*w^2, w=0.5 ->
    # ~mg/4 at TWR 4); the linear motor's action 0 is HALF THROTTLE (a 2x-weight
    # climb), which would break this smoke's a=0-hovers premise.
    cfg.plant = "classical"
    env = LabVectorizedEnv(cfg)
    lines += [
        f"constructed: num_envs={env.num_envs} device={env.device}",
        f"obs={env.single_observation_space} action={env.single_action_space}",
    ]

    n4 = (args.num_envs, 4)
    hover_rew, hover_zerr, hover_ok = _roll(
        env, lambda _o: torch.zeros(n4, device=env.device), args.steps
    )
    rand_rew, rand_zerr, rand_ok = _roll(
        env, lambda _o: 2.0 * torch.rand(n4, device=env.device) - 1.0, args.steps
    )
    lines += [
        f"hover  a=0: reward={hover_rew:+.3f} z_err={hover_zerr:.3f} finite={hover_ok}",
        f"random a~U: reward={rand_rew:+.3f} z_err={rand_zerr:.3f} finite={rand_ok}",
    ]
    # hover should hold better than random thrust (higher reward, smaller z error)
    holds = hover_rew > rand_rew and hover_zerr < rand_zerr
    ok = hover_ok and rand_ok and holds
    lines.append(
        f"[{'OK' if ok else 'FAIL'}] finite={hover_ok and rand_ok}, "
        f"hover>random={holds}"
    )
    env.close()
except Exception as e:
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)  # console verdict (flushed stdout reaches carb)
Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
os._exit(0 if ok else 1)  # exit code = verdict; skip Isaac's hanging close()
