"""Post-boot builders: structured `RunCfg` -> Isaac Lab env cfg + rsl_rl agent cfg.

Imports `isaaclab` / `isaaclab_rl`, so import only AFTER the AppLauncher boot (with the
rest of the example heavy imports). Shared by `race_train.py` and `race_eval.py` so the
RunCfg -> concrete-cfg mapping lives in ONE place and the policy can't drift
between training and rollout.

The PPO hyperparameters track the installed rsl_rl 3.0 cfg surface, which moved on from
IDR's 2.3 template: `obs_groups` is required on the runner cfg, and the policy carries
`actor_obs_normalization` / `critic_obs_normalization` replace the deprecated
`empirical_normalization`. Values otherwise mirror IDR's racer (lr 3e-4, gae 0.95,
clip 0.2); gamma defaults to 0.999 -- a regulation task must value the full episode.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)

from isaacflight.lab.runner import LabVectorizedEnvCfg
from isaacflight.payload import PayloadCfg
from isaacflight.tasks import (
    DEFAULT_GATE_POS,
    DEFAULT_GATE_YAW,
    FIGURE8_GATE_POS,
    FIGURE8_GATE_YAW,
    HoverTask,
    PayloadTrackTask,
    RaceTask,
)
from isaacflight.wind import WindCfg

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from isaacflight.task import TaskFactory


def _task_factory(cfg: DictConfig) -> TaskFactory:
    """Map the run config's task NAME to a `(num_envs, device) -> Task` factory.

    The example layer may know the built-in tasks by name; the kernel runner
    (`LabVectorizedEnv`) may not -- it just hosts whatever this builds.
    """
    if cfg.task == "race":
        tracks = {
            "diamond": (DEFAULT_GATE_POS, DEFAULT_GATE_YAW),
            "figure8": (FIGURE8_GATE_POS, FIGURE8_GATE_YAW),
        }
        if cfg.env.track not in tracks:
            raise ValueError(
                f"unknown track '{cfg.env.track}' (use {' | '.join(tracks)})"
            )
        gate_pos, gate_yaw = tracks[cfg.env.track]
        collide = cfg.env.collide_crash
        return lambda n, d: RaceTask(
            n, d, gate_pos=gate_pos, gate_yaw=gate_yaw, collide_crash=collide
        )
    if cfg.task == "hover":
        return HoverTask  # the class IS a (num_envs, device) -> Task factory
    if cfg.task == "payload_track":
        # The task's cable length must match the rig make_env_cfg composes -- both
        # read the PayloadCfg defaults, the single source for the rig geometry.
        length = PayloadCfg().cable_length
        return lambda n, d: PayloadTrackTask(n, d, cable_length=length)
    raise ValueError(
        f"unknown task '{cfg.task}' (use 'hover' | 'race' | 'payload_track')"
    )


def make_env_cfg(
    cfg: DictConfig, *, num_envs: int, seed: int, device: str
) -> LabVectorizedEnvCfg:
    """Build the env cfg from the run config (num_envs/seed vary by script)."""
    env_cfg = LabVectorizedEnvCfg()
    env_cfg.scene.num_envs = num_envs
    env_cfg.sim.device = device
    env_cfg.seed = seed
    env_cfg.episode_length_s = cfg.env.episode_length_s
    # Inject the Task; the env sizes obs space from the task's OBS_DIM.
    env_cfg.task_factory = _task_factory(cfg)
    env_cfg.airframe = cfg.env.airframe  # conf/airframe/<name>.yaml
    env_cfg.plant = cfg.env.plant  # optional motor-kind override
    env_cfg.max_thrust = cfg.env.max_thrust  # optional max-thrust override
    env_cfg.dr_max_thrust = cfg.env.dr_max_thrust  # per-env motor DR bands
    env_cfg.dr_tau = cfg.env.dr_tau
    # Slung rig + wind: the payload task cannot fly without its rig, so it is
    # force-enabled; the wind fields assemble a WindCfg (speed band -> per-episode
    # steady speed + heading DR via WindField.reset).
    if cfg.env.payload or cfg.task == "payload_track":
        env_cfg.payload = PayloadCfg()
    windy = (
        cfg.env.wind_gust_std > 0.0
        or cfg.env.wind_gust_hi > 0.0
        or cfg.env.wind_speed_hi > 0.0
    )
    if windy:
        band = cfg.env.wind_speed_lo, cfg.env.wind_speed_hi
        env_cfg.wind = WindCfg(
            gust_std=cfg.env.wind_gust_std,
            steady_speed_range=band if cfg.env.wind_speed_hi > 0.0 else None,
            gust_std_range=(
                (0.0, cfg.env.wind_gust_hi) if cfg.env.wind_gust_hi > 0.0 else None
            ),
        )
    # The env self-wires the airframe USD onto the scene from env_cfg.airframe.
    return env_cfg


def make_agent_cfg(cfg: DictConfig, *, device: str) -> RslRlOnPolicyRunnerCfg:
    """Build the PPO runner cfg from the run config (fields track rsl_rl 3.0)."""
    a = cfg.agent
    return RslRlOnPolicyRunnerCfg(
        seed=a.seed,
        device=device,
        num_steps_per_env=a.num_steps_per_env,
        max_iterations=a.max_iterations,
        save_interval=a.save_interval,
        experiment_name=cfg.run_name,
        # HoverTask emits a single "policy" obs group; the critic shares it (no
        # privileged obs yet -- a manipulation task would add a "critic" group here).
        obs_groups={"policy": ["policy"], "critic": ["policy"]},
        policy=RslRlPpoActorCriticCfg(
            init_noise_std=1.0,
            actor_obs_normalization=a.obs_normalization,
            critic_obs_normalization=a.obs_normalization,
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
            learning_rate=a.learning_rate,
            schedule="adaptive",
            gamma=a.gamma,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
    )
