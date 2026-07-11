"""Hand-rolled PPO trainer -- kept to show you the FULL rsl_rl wiring, once.

The normal path is the packaged trainer, which hosts any task on the contract:

    uv run --group isaaclab isaacflight-train task=hover run_name=hover
    uv run --group isaaclab isaacflight-train task=custom_task:SimpleHoverTask

This file is the ONE deliberately hand-rolled copy: it boots Isaac, injects
`SimpleHoverTask` (custom_task.py) via the public `cfg.task_factory`, and spells out
the complete rsl_rl agent config -- the same values the packaged trainer produces --
so when you need a custom PPO variant, training callbacks, or a different RL library,
THIS is the wiring you fork. Checkpoints land under `--log_dir`.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -u train_by_hand.py --headless --iterations 50 --num_envs 4096
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(
    description="Hand-rolled PPO trainer (the packaged path is isaacflight-train)"
)
parser.add_argument("--num_envs", type=int, default=4096, help="parallel envs")
parser.add_argument("--iterations", type=int, default=50, help="PPO iterations")
parser.add_argument("--seed", type=int, default=42, help="RNG seed")
parser.add_argument("--log_dir", type=str, default="train_out/hover", help="ckpt dir")
AppLauncher.add_app_launcher_args(parser)  # adds --headless, --device, ...
args = parser.parse_args()

# Boot the sim BEFORE importing anything under isaaclab / isaacflight.lab (they need a
# live app); the post-boot imports are E402-suppressed (import-not-at-top-of-file).
app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from custom_task import SimpleHoverTask  # noqa: E402  our Task, defined in this project
from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg  # noqa: E402

# 1. Env cfg. Scale the batch, pick the device, and inject our Task (below).
env_cfg = LabVectorizedEnvCfg()
env_cfg.scene.num_envs = args.num_envs
env_cfg.sim.device = args.device
env_cfg.seed = args.seed
# Inject OUR Task: a `(num_envs, device) -> Task` factory. The env sizes its observation
# space from SimpleHoverTask.OBS_DIM automatically -- no hand-synced obs width, and the
# kernel runner never imports or names our task.
env_cfg.task_factory = lambda n, d: SimpleHoverTask(n, d)

# 2. Agent cfg, SPELLED OUT (public API teaches the full stack; mirrors the private
#    isaacflight.examples._builders.make_agent_cfg a real client cannot reach into).
agent_cfg = RslRlOnPolicyRunnerCfg(
    seed=args.seed,
    device=args.device,
    num_steps_per_env=24,
    max_iterations=args.iterations,
    save_interval=50,
    experiment_name="hover",
    # SimpleHoverTask emits one "policy" obs group; the critic shares it (no priv. obs).
    obs_groups={"policy": ["policy"], "critic": ["policy"]},
    policy=RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        actor_obs_normalization=False,
        critic_obs_normalization=False,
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
        gamma=0.999,  # a regulation task must value the full episode
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    ),
)

# 3. Build -> wrap -> train. RslRlVecEnvWrapper adapts DirectRLEnv to rsl_rl's VecEnv.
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
runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
env.close()

# learn() saves model_{last_iter}.pt after the loop; last_iter = iterations - 1.
ckpt = log_dir / f"model_{args.iterations - 1}.pt"
print(f"[train] done; checkpoint={ckpt} exists={ckpt.exists()}", flush=True)
sim_app.close()
