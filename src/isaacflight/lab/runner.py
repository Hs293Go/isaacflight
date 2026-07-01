"""LabVectorizedEnv: the kernel `VectorizedRunner` realized as an Isaac Lab DirectRLEnv.

This is where the kernel contracts compose into the validated GPU-parallel training path
(IDR's ~257k steps/s). A `DirectRLEnv` whose step pipeline delegates to the kernel:
`ArticulationVehicle` reads/writes the batched State, a `QuadrotorPlant` allocates the
rotor wrench, and a `Task` supplies obs/reward/done. The free-flyer racer + `HoverTask`
is the minimal instance; swap the Task (racing course, manipulation reach) without
touching the loop.

The vectorized execution model has no `Backend`: the trainer supplies actions (the
"backend" role lives outside the env, in the policy), so this realizes the kernel's
`VectorizedRunner` role rather than subclassing it -- DirectRLEnv already owns the
batched, non-blocking step(action) machinery. The lockstep/SITL `Backend` round-trip
lives only in the `LockstepRunner`.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python -m isaacflight.examples.smoke_runner --headless
"""

from __future__ import annotations

from pathlib import Path

from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
import torch

from isaacflight import Actuation, QuadrotorPlant
from isaacflight.lab.vehicle import ArticulationVehicle
from isaacflight.tasks import HoverTask

# Borrowed free-flyer asset (see examples/smoke.py); vendor our own later.
_RACER_USD = str(
    Path(__file__).resolve().parents[4]
    / "isaac-drone-racing/src/isaacrace/assets/racer.usd"
)
_G = 9.81


@configclass
class LabVectorizedEnvCfg(DirectRLEnvCfg):
    """Config for the minimal hover instance of the vectorized runner."""

    decimation = 1  # 100 Hz control at dt=0.01
    episode_length_s = 8.0
    action_space = 4  # per-rotor command [-1, 1]
    observation_space = HoverTask.OBS_DIM
    state_space = 0

    sim: SimulationCfg = SimulationCfg(dt=0.01, render_interval=1)
    scene: InteractiveSceneCfg = InteractiveSceneCfg(
        num_envs=64, env_spacing=4.0, replicate_physics=True
    )
    robot: ArticulationCfg = ArticulationCfg(
        prim_path="/World/envs/env_.*/Robot",
        spawn=sim_utils.UsdFileCfg(usd_path=_RACER_USD),
        init_state=ArticulationCfg.InitialStateCfg(
            pos=(0.0, 0.0, 1.5), joint_pos={}, joint_vel={}
        ),
        actuators={},  # 0-DOF free-flyer (props are nulled fixed-joint links)
    )

    # custom (not part of DirectRLEnvCfg)
    target: tuple[float, float, float] = (0.0, 0.0, 1.5)
    spawn_noise: float = 0.3  # uniform +/- box around the init pose [m]


class LabVectorizedEnv(DirectRLEnv):
    """GPU-parallel hover over the kernel contracts (Vehicle + plant + Task)."""

    cfg: LabVectorizedEnvCfg

    def __init__(self, cfg: LabVectorizedEnvCfg, render_mode: str | None = None, **kw):
        """Build the env, then wire the kernel Vehicle / plant / Task over it."""
        super().__init__(cfg, render_mode, **kw)
        dev = self.device
        self._vehicle = ArticulationVehicle(
            self._robot,
            env_origins=self.scene.env_origins,
            dt=self.cfg.sim.dt,
            body_name="body",
            plant=QuadrotorPlant.sourceone_racer().to(dev),
        )
        self._task = HoverTask(self.num_envs, dev, target=cfg.target)
        self._actions = torch.zeros((self.num_envs, 4), device=dev)
        # Reference command -> thrust motor model (the pluggable bit the plant omits):
        # action 0 -> hover, +1 -> 2x hover, -1 -> 0. Hover/rotor = m*g/4.
        mass = self._robot.root_physx_view.get_masses().sum(dim=-1).to(dev)  # (n,)
        self._hover = (mass * _G / 4.0)[..., None]  # (n, 1)

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        ground = sim_utils.GroundPlaneCfg(color=None)  # keep the USD blue grid
        ground.func("/World/ground", ground)
        self.scene.clone_environments(copy_from_source=False)
        sim_utils.DomeLightCfg(intensity=1500.0, color=(0.8, 0.85, 0.92)).func(
            "/World/Light", sim_utils.DomeLightCfg(intensity=1500.0)
        )

    def _action_to_thrust(self, actions: torch.Tensor) -> torch.Tensor:
        """Reference motor model: normalized command [-1, 1] -> per-rotor thrust [N]."""
        return (self._hover * (1.0 + actions)).clamp(min=0.0)

    # ------------------------------------------------------------- step pipeline
    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clamp(-1.0, 1.0)
        self._task.pre_step(self._vehicle.read_state())
        self._vehicle.commit_step()  # latch v_before for the accel finite-diff

    def _apply_action(self):
        thrust = self._action_to_thrust(self._actions)
        self._vehicle.apply_actuation(Actuation(rotor=thrust))

    def _get_observations(self) -> dict:
        return {"policy": self._task.observation(self._vehicle.read_state())}

    def _get_rewards(self) -> torch.Tensor:
        return self._task.reward(self._vehicle.read_state())

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        died = self._task.done(self._vehicle.read_state())
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return died, truncated

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._task.reset(env_ids)
        self._vehicle.reset(env_ids)
        root = self._robot.data.default_root_state[env_ids].clone()
        noise = self.cfg.spawn_noise * (2.0 * torch.rand_like(root[:, :3]) - 1.0)
        root[:, :3] += self.scene.env_origins[env_ids] + noise
        self._robot.write_root_pose_to_sim(root[:, :7], env_ids)
        self._robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
