"""Train a PPO perception-aware tracking policy on isaacflight (the PAMPC problem).

Self-contained downstream client (public API only): boots Isaac, injects our own
`PerceptionTrackTask` (track_task.py) into `LabVectorizedEnv` via `cfg.task_factory`,
and trains the coupled orbit + camera-pointing controller with `OnPolicyRunner`. The
agent config mirrors examples._builders.make_agent_cfg (spelled out — a real client
can't reach that private helper). Checkpoints land under `--log_dir`.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -u train_track.py --headless --iterations 300 --num_envs 4096
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Train a perception-aware tracking policy")
parser.add_argument("--num_envs", type=int, default=4096, help="parallel envs")
parser.add_argument("--iterations", type=int, default=300, help="PPO iterations")
parser.add_argument("--seed", type=int, default=42, help="RNG seed")
parser.add_argument("--log_dir", type=str, default="train_out/track", help="ckpt dir")
parser.add_argument("--resume", type=str, default="", help="checkpoint .pt to continue")
AppLauncher.add_app_launcher_args(parser)  # adds --headless, --device, ...
args = parser.parse_args()

# Boot the sim BEFORE importing anything under isaaclab / isaacflight.lab.
app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg  # noqa: E402
from track_task import PerceptionTrackTask  # noqa: E402  our Task, defined here

# 1. Env cfg. Scale the batch, pick the device, inject our Task; a longer episode buys
#    ~2 laps of the 6 s orbit so the return reflects sustained tracking.
env_cfg = LabVectorizedEnvCfg()
env_cfg.scene.num_envs = args.num_envs
env_cfg.sim.device = args.device
env_cfg.seed = args.seed
env_cfg.episode_length_s = 12.0
env_cfg.task_factory = PerceptionTrackTask  # the class IS a (num_envs, device) factory

# 2. Agent cfg, spelled out (mirrors examples._builders.make_agent_cfg).
agent_cfg = RslRlOnPolicyRunnerCfg(
    seed=args.seed,
    device=args.device,
    num_steps_per_env=24,
    max_iterations=args.iterations,
    save_interval=50,
    experiment_name="track",
    obs_groups={"policy": ["policy"], "critic": ["policy"]},
    policy=RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=True,  # world-frame errors + body signals: normalize
        critic_obs_normalization=True,
        actor_hidden_dims=[128, 128],
        critic_hidden_dims=[128, 128],
        activation="elu",
    ),
    algorithm=RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.0,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=3.0e-4,
        schedule="adaptive",
        gamma=0.999,  # a tracking task must value the full episode
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    ),
)

# 3. Build -> wrap -> train.
log_dir = Path(args.log_dir).resolve()
env = RslRlVecEnvWrapper(LabVectorizedEnv(env_cfg))
print(
    f"[train] num_envs={args.num_envs} iters={args.iterations} "
    f"device={args.device} log_dir={log_dir}",
    flush=True,
)
runner = OnPolicyRunner(
    env, agent_cfg.to_dict(), log_dir=str(log_dir), device=args.device
)
if args.resume:  # continue from a prior checkpoint (chain past a run-length cap)
    runner.load(args.resume, load_optimizer=True)
    print(f"[train] resumed from {args.resume}", flush=True)
runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
env.close()

ckpt = log_dir / f"model_{args.iterations - 1}.pt"
print(f"[train] done; checkpoint={ckpt} exists={ckpt.exists()}", flush=True)
sim_app.close()
