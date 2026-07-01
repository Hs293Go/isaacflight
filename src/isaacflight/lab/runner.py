"""LabVectorizedEnv: the kernel `VectorizedRunner` realized as an Isaac Lab DirectRLEnv.

This is where the kernel contracts compose into the validated GPU-parallel training path
(IDR's ~257k steps/s). A `DirectRLEnv` whose step pipeline delegates to the kernel:
`ArticulationVehicle` reads/writes the batched State and applies per-rotor thrust
force-at-links, and a `Task` supplies obs/reward/done. The free-flyer racer +
`HoverTask` is the minimal instance; swap the Task (racing course, manipulation
reach) without touching the loop.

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

from isaacflight import Actuation
from isaacflight.airframe import build_quadrotor, load_airframe
from isaacflight.lab.vehicle import ArticulationVehicle
from isaacflight.tasks import HoverTask, RaceTask

# Borrowed free-flyer asset (see examples/smoke.py); vendor our own later.
_RACER_USD = str(
    Path(__file__).resolve().parents[4]
    / "isaac-drone-racing/src/isaacrace/assets/racer.usd"
)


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
    task: str = "hover"  # which kernel Task to host: "hover" | "race"
    target: tuple[float, float, float] = (0.0, 0.0, 1.5)  # hover setpoint
    spawn_noise: float = 0.3  # uniform +/- box around the init pose [m]
    collide_crash: bool = False  # race: off-window gate-plane crossing is fatal (IDR)
    effectiveness: bool = False  # use IDR's classical plant (faithful sim2sim, path a)
    airframe: str = "sourceone_racer"  # conf/airframe/<name>.yaml (USD + geometry)
    plant: str = ""  # override the airframe motor: "" (spec) | "linear" | "classical"
    rate_penalty: float = 0.001  # idr: reward -= this * |body rates| (racer used 5e-4)
    max_thrust: float = 0.0  # override per-rotor max thrust [N] (0 = spec)


class LabVectorizedEnv(DirectRLEnv):
    """GPU-parallel hover over the kernel contracts (Vehicle + plant + Task)."""

    cfg: LabVectorizedEnvCfg

    def __init__(self, cfg: LabVectorizedEnvCfg, render_mode: str | None = None, **kw):
        """Build the env, then wire the kernel Vehicle / plant / Task over it."""
        super().__init__(cfg, render_mode, **kw)
        dev = self.device
        # Data-driven airframe: conf/airframe/<name>.yaml -> USD (on the scene) +
        # geometry + motor; env.plant / env.max_thrust override the motor kind / thrust
        # (InstantMotor linear | LaggedMotor classical lag + dW). PhysX integrates.
        af = load_airframe(cfg.airframe)
        if cfg.plant:  # "linear" -> instant, "classical" -> lagged
            af.motor.kind = "lagged" if cfg.plant == "classical" else "instant"
        if cfg.max_thrust:  # a fixed override wins over a twr spec
            af.motor.max_thrust, af.motor.twr = cfg.max_thrust, None
        mass = float(self._robot.root_physx_view.get_masses().sum(dim=-1)[0])
        self._quad = build_quadrotor(af, self.num_envs, dev, mass=mass)
        self._vehicle = ArticulationVehicle(
            self._robot,
            env_origins=self.scene.env_origins,
            dt=self.cfg.sim.dt,
            body_name="body",
            rotor_xy=self._quad.rotor_offsets,  # assert link order == geometry order
        )
        # Pluggable Task over the same env/loop (the runner docstring's promise): swap
        # the racing course / manipulation reach without touching the step pipeline.
        if cfg.task == "idr":  # sim2sim: host IDR's RaceCourseTorch (20-d build_obs)
            from isaacflight.examples._idr_task import IDRRaceTask

            self._task = IDRRaceTask(self.num_envs, dev, rate_penalty=cfg.rate_penalty)
        elif cfg.task == "race":
            self._task = RaceTask(self.num_envs, dev, collide_crash=cfg.collide_crash)
        else:
            self._task = HoverTask(self.num_envs, dev, target=cfg.target)
        self._actions = torch.zeros((self.num_envs, 4), device=dev)
        # Optional faithful IDR classical plant (path a): action + velocity -> a body
        # wrench + the REAL lagged motor_w for the obs (not the simple thrust curve).
        self._eff = None
        if cfg.effectiveness:
            from isaacflight.examples._effectiveness import EffectivenessQuadrotor

            mass = self._robot.root_physx_view.get_masses().sum(dim=-1).to(dev)
            self._eff = EffectivenessQuadrotor(
                self.num_envs, dev, mass, dt_s=self.cfg.sim.dt
            )

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        ground = sim_utils.GroundPlaneCfg(color=None)  # keep the USD blue grid
        ground.func("/World/ground", ground)
        self.scene.clone_environments(copy_from_source=False)
        sim_utils.DomeLightCfg(intensity=1500.0, color=(0.8, 0.85, 0.92)).func(
            "/World/Light", sim_utils.DomeLightCfg(intensity=1500.0)
        )

    # ------------------------------------------------------------- step pipeline
    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clamp(-1.0, 1.0)
        if hasattr(self._task, "set_command"):  # IDR obs needs motor_w (~ the command)
            self._task.set_command(self._actions)
        self._task.pre_step(self._vehicle.read_state())
        self._vehicle.commit_step()  # latch v_before for the accel finite-diff

    def _apply_action(self):
        if self._eff is not None:  # faithful IDR classical plant (effectiveness model)
            vb = self._robot.data.root_lin_vel_b
            force, torque = self._eff.wrench(self._actions, vb)
            self._vehicle.apply_actuation(Actuation(wrench=(force, torque)))
            if hasattr(self._task, "set_motor_state"):  # the REAL motor_w for the obs
                self._task.set_motor_state(self._eff.motor_state)
            return
        # Force-at-links: per-rotor thrust at the rotor links (PhysX forms r x F) + the
        # yaw couple on the body -- favored over the deprecated lumped mixing.
        thrust, yaw = self._quad.thrusts(self._actions, self.cfg.sim.dt)
        body_torque = torch.zeros((self.num_envs, 3), device=thrust.device)
        body_torque[:, 2] = yaw
        self._vehicle.apply_actuation(
            Actuation(rotor_thrust=thrust, body_torque=body_torque)
        )
        ms = self._quad.motor_state  # IF's real motor state -> the IDR obs motor_w slot
        if ms is not None and hasattr(self._task, "set_motor_state"):
            self._task.set_motor_state(ms)

    def _get_observations(self) -> dict:
        return {"policy": self._task.observation(self._vehicle.read_state())}

    def _get_rewards(self) -> torch.Tensor:
        return self._task.reward(self._vehicle.read_state())

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        state = self._vehicle.read_state()
        self._task.post_step(state)  # first post-physics callback: latch the transition
        self.extras.update(self._task.metrics())  # e.g. race gates_passed -> play/logs
        died = self._task.done(state)
        truncated = self.episode_length_buf >= self.max_episode_length - 1
        return died, truncated

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        self._task.reset(env_ids)
        self._vehicle.reset(env_ids)
        self._quad.reset(env_ids)  # no-op for InstantMotor; resets the LaggedMotor
        if self._eff is not None:
            self._eff.reset(env_ids)
        spawn = self._task.initial_state(env_ids)
        if spawn is not None:
            # Task owns the spawn (racing: behind a random gate). ENU-FLU -> Isaac: add
            # env origins, convert the quat xyzw -> wxyz at the boundary.
            pos = spawn["position"] + self.scene.env_origins[env_ids]
            quat_wxyz = spawn["attitude"][:, [3, 0, 1, 2]]
            pose = torch.cat([pos, quat_wxyz], dim=-1)
            self._robot.write_root_pose_to_sim(pose, env_ids)
            vel = torch.cat(
                [spawn["linear_velocity"], spawn["angular_velocity"]], dim=-1
            )
            self._robot.write_root_velocity_to_sim(vel, env_ids)
        else:
            root = self._robot.data.default_root_state[env_ids].clone()
            noise = self.cfg.spawn_noise * (2.0 * torch.rand_like(root[:, :3]) - 1.0)
            root[:, :3] += self.scene.env_origins[env_ids] + noise
            self._robot.write_root_pose_to_sim(root[:, :7], env_ids)
            self._robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
