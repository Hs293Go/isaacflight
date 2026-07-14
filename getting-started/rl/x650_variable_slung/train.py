"""Train rotor-level PPO on the PhysX X650 variable-cable slung-load task.

Run from the repository root after installing the Isaac Lab dependency group:

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -u getting-started/rl/x650_variable_slung/train.py --headless
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--num_envs", type=int, default=1024)
parser.add_argument("--iterations", type=int, default=1500)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument(
    "--trajectory", choices=("circle", "tilted_figure8"), default="circle"
)
parser.add_argument("--log_dir", default="train_out/x650_variable_slung_circle")
parser.add_argument("--resume", default="", help="optional rsl_rl checkpoint")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app_launcher = AppLauncher(args)
sim_app = app_launcher.app

from isaaclab.actuators import ImplicitActuatorCfg  # noqa: E402
from isaaclab_rl.rsl_rl import (  # noqa: E402
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
    RslRlVecEnvWrapper,
)
from rsl_rl.runners import OnPolicyRunner  # noqa: E402

from isaacflight import VariableLengthPayloadCfg  # noqa: E402
from isaacflight.examples.x650_slung_task import (  # noqa: E402
    VariableCableTaskCfg,
    VariableCableTrackTask,
)
from isaacflight.lab.x650_slung_env import (  # noqa: E402
    X650VariableSlungEnv,
    X650VariableSlungEnvCfg,
)


def make_env_cfg() -> X650VariableSlungEnvCfg:
    """Compose the X650, active cable, reference, and PhysX timing."""
    cfg = X650VariableSlungEnvCfg()
    cfg.scene.num_envs = args.num_envs
    cfg.scene.env_spacing = 5.0
    cfg.sim.device = args.device
    cfg.sim.dt = 0.004  # 250 Hz motor/PhysX update
    cfg.sim.render_interval = 2
    cfg.decimation = 2  # 125 Hz policy + independent cable controller
    cfg.episode_length_s = 12.0
    cfg.seed = args.seed
    cfg.airframe = "x650"
    cfg.payload = VariableLengthPayloadCfg()
    # The winch is effort-controlled. Rotor visuals are updated directly from the
    # identified lagged speeds; the spherical cable joints remain passive.
    cfg.robot.actuators = {
        "winch": ImplicitActuatorCfg(
            joint_names_expr=["joint_winch"],
            effort_limit_sim=15.0,
            stiffness=0.0,
            damping=0.0,
        )
    }
    task_cfg = VariableCableTaskCfg(trajectory=args.trajectory)
    cfg.task_factory = lambda n, d: VariableCableTrackTask(
        n, d, dt=cfg.sim.dt * cfg.decimation, cfg=task_cfg
    )
    return cfg


def make_agent_cfg() -> RslRlOnPolicyRunnerCfg:
    """PPO settings for the 41-state, four-rotor policy."""
    return RslRlOnPolicyRunnerCfg(
        seed=args.seed,
        device=args.device,
        num_steps_per_env=32,
        max_iterations=args.iterations,
        save_interval=100,
        experiment_name="x650_variable_slung",
        obs_groups={"policy": ["policy"], "critic": ["policy"]},
        policy=RslRlPpoActorCriticCfg(
            init_noise_std=0.15,
            actor_obs_normalization=True,
            critic_obs_normalization=True,
            actor_hidden_dims=[256, 256, 128],
            critic_hidden_dims=[256, 256, 128],
            activation="elu",
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.002,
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


log_dir = Path(args.log_dir).resolve()
log_dir.mkdir(parents=True, exist_ok=True)
env = RslRlVecEnvWrapper(X650VariableSlungEnv(make_env_cfg()))
agent_cfg = make_agent_cfg()
print(
    f"[train] trajectory={args.trajectory} envs={args.num_envs} "
    f"iterations={args.iterations} device={args.device} log_dir={log_dir}",
    flush=True,
)
runner = OnPolicyRunner(env, agent_cfg.to_dict(), str(log_dir), device=args.device)
if args.resume:
    runner.load(args.resume)
    print(f"[train] resumed from {args.resume}", flush=True)
runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=False)
env.close()
print(f"[train] complete: {log_dir}", flush=True)
sim_app.close()
