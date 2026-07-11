"""Roll out a trained isaacflight hover policy and report the held-hover distance.

Downstream-consumer counterpart to `train_by_hand.py`, public API only: loads the latest
rsl_rl checkpoint, runs the deterministic inference policy on a fresh batch of hover
envs, and reports the mean distance to the target over the whole rollout (all envs, all
steps -- including the spawn transient, so it is not a cherry-picked best rollout).
Mirrors the logic of `isaacflight.examples.race_eval` without importing its private
helpers.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -u play_hover.py --headless
"""

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="Roll out a trained hover policy")
parser.add_argument("--num_envs", type=int, default=64, help="parallel eval envs")
parser.add_argument("--steps", type=int, default=400, help="rollout steps")
parser.add_argument("--seed", type=int, default=7, help="RNG seed")
parser.add_argument("--log_dir", type=str, default="train_out/hover", help="run dir")
parser.add_argument("--checkpoint", type=str, default="", help="explicit .pt")
parser.add_argument("--held_tol", type=float, default=0.5, help="held verdict [m]")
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
import torch  # noqa: E402

from custom_task import SimpleHoverTask  # noqa: E402  our Task, defined in this project
from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg  # noqa: E402


def _latest_ckpt(log_dir: Path) -> Path:
    """Return the newest model_*.pt under `log_dir`, by iteration index."""
    cks = sorted(log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not cks:
        raise FileNotFoundError(f"no model_*.pt under {log_dir}")
    return cks[-1]


log_dir = Path(args.log_dir).resolve()
ckpt = Path(args.checkpoint) if args.checkpoint else _latest_ckpt(log_dir)

# Same env + agent architecture as train_by_hand.py, so the checkpoint loads cleanly.
env_cfg = LabVectorizedEnvCfg()
env_cfg.scene.num_envs = args.num_envs
env_cfg.sim.device = args.device
env_cfg.seed = args.seed
env_cfg.task_factory = lambda n, d: SimpleHoverTask(
    n, d
)  # same Task as train_by_hand.py
env = RslRlVecEnvWrapper(LabVectorizedEnv(env_cfg))

agent_cfg = RslRlOnPolicyRunnerCfg(
    seed=args.seed,
    device=args.device,
    num_steps_per_env=24,
    max_iterations=1,  # unused for rollout; the ctor just needs a valid value
    save_interval=50,
    experiment_name="hover",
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
        gamma=0.999,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    ),
)

# Rebuild the runner with no log_dir (no writer) just to host + load the policy.
runner = OnPolicyRunner(env, agent_cfg.to_dict(), log_dir=None, device=args.device)
runner.load(str(ckpt), load_optimizer=False)
policy = runner.get_inference_policy(device=args.device)

obs = env.get_observations()  # rsl_rl 3.0 wrapper returns a TensorDict
dist_sum = 0.0
for _ in range(args.steps):
    with torch.inference_mode():
        actions = policy(obs)
    obs, _rew, _dones, _extras = env.step(actions)
    rel = obs["policy"][:, 0:3]  # SimpleHoverTask obs[:, 0:3] = target - position
    dist_sum += float(torch.linalg.norm(rel, dim=-1).mean())
env.close()

mean_dist = dist_sum / args.steps
held = mean_dist < args.held_tol
print(f"checkpoint={ckpt}", flush=True)
print(
    f"rollout steps={args.steps} num_envs={args.num_envs} "
    f"mean_dist={mean_dist:.3f} m held(<{args.held_tol}m)={held}",
    flush=True,
)
sim_app.close()
