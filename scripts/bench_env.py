"""End-to-end env throughput: LabVectorizedEnv steps/sec vs num_envs.

The FPS-vs-parallelism protocol the incumbents publish (OmniDrones RA-L Table III;
Aerial Gym RA-L'25): step the full env -- PhysX articulations, kernel Task obs/reward,
airframe motor model -- with random actions, and report total env-steps/sec
(steps x num_envs / wall time) per batch size. Results mirror to a pollable file
(Isaac can hang on close; poll, don't wait):

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python scripts/bench_env.py --headless [--envs 1024 2048 4096]
"""

import argparse
import os
from pathlib import Path
import time

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="env steps/sec vs num_envs")
parser.add_argument("--envs", type=int, nargs="+", default=[1024, 2048, 4096])
parser.add_argument("--steps", type=int, default=300, help="timed steps per size")
parser.add_argument("--warmup", type=int, default=50, help="untimed warmup steps")
parser.add_argument("--out", default="/tmp/isaacflight_bench_env.txt")  # noqa: S108
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from _hover_task import HoverTask  # noqa: E402, PLC2701  (sibling fixture)
import torch  # noqa: E402

from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg  # noqa: E402

lines = []
try:
    for n in args.envs:
        cfg = LabVectorizedEnvCfg()
        cfg.scene.num_envs = n
        cfg.sim.device = args.device
        cfg.task_factory = HoverTask
        env = LabVectorizedEnv(cfg)
        env.reset()
        act = torch.zeros(n, env.cfg.action_space, device=env.device)
        with torch.inference_mode():
            for _ in range(args.warmup):
                env.step(torch.rand_like(act) * 2 - 1)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(args.steps):
                env.step(torch.rand_like(act) * 2 - 1)
            if args.device.startswith("cuda"):
                torch.cuda.synchronize()
        dt_wall = time.perf_counter() - t0
        fps = args.steps * n / dt_wall
        lines.append(
            f"num_envs={n:6d}  steps/s={fps:12,.0f}  "
            f"({args.steps} steps in {dt_wall:.2f}s, device={args.device})"
        )
        print(lines[-1], flush=True)
        env.close()
    lines.append("[OK]")
except Exception as e:  # mirror the failure -- the poller must see it
    import traceback

    lines += ["[FAIL] " + repr(e), traceback.format_exc()]

print("\n".join(lines), flush=True)
Path(args.out).write_text("\n".join(lines) + "\n", encoding="utf-8")
os._exit(0 if "[OK]" in lines else 1)  # skip the sim_app.close() hang
