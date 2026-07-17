"""LabVectorizedEnv: the kernel `VectorizedRunner` realized as an Isaac Lab DirectRLEnv.

This is where the kernel contracts compose into the validated GPU-parallel training path
(IDR's ~257k steps/s). A `DirectRLEnv` whose step pipeline delegates to the kernel:
`ArticulationVehicle` reads/writes the batched State and applies per-rotor thrust
force-at-links, and a `Task` supplies obs/reward/done. The env is **task-agnostic** --
the caller injects the Task via `cfg.task_factory`, so a downstream user hosts their own
problem (hold a pose, fly a course, reach a target) without the kernel naming it.

The vectorized execution model has no `Backend`: the trainer supplies actions (the
"backend" role lives outside the env, in the policy), so this realizes the kernel's
`VectorizedRunner` role rather than subclassing it -- DirectRLEnv already owns the
batched, non-blocking step(action) machinery. The lockstep/SITL `Backend` round-trip
lives only in the `LockstepRunner`.

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
        python scripts/smoke_runner.py --headless
"""

from __future__ import annotations

from typing import Literal

from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
import isaaclab.sim as sim_utils
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass
import torch

from isaacflight import (
    ActionDelay,
    Actuation,
    Eskf,
    InertialProperties,
    PinvAllocator,
    RateController,
    conversions,
    so3,
)
from isaacflight.airframe import build_quadrotor, load_airframe
from isaacflight.assets import asset_path
from isaacflight.lab.slung import author_slung_rig
from isaacflight.lab.vehicle import ArticulationVehicle
from isaacflight.motor import MotorDRConfig
from isaacflight.payload import PayloadCfg
from isaacflight.sensors import (
    Imu,
    ImuNoiseConfig,
    LocalPosition,
    LocalPositionNoiseConfig,
    Magnetometer,
    MagnetometerNoiseConfig,
)
from isaacflight.task import TaskFactory
from isaacflight.wind import WindCfg, WindField, quadratic_drag

_RACER_USD = str(asset_path("racer.usd"))
_GRAVITY = 9.81  # [m/s^2] -- the CTBR hover-thrust normalization


@configclass
class LabVectorizedEnvCfg(DirectRLEnvCfg):
    """Config for the vectorized runner. Task-agnostic: inject `task_factory`."""

    decimation = 1  # 100 Hz control at dt=0.01
    episode_length_s = 8.0
    action_space = 4  # per-rotor command [-1, 1]
    observation_space = 0  # auto-set from the injected task's OBS_DIM (see __init__)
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
    task_factory: TaskFactory | None = None  # (num_envs, device) -> Task (required)
    spawn_noise: float = 0.3  # uniform +/- box around the init pose [m]
    # Action mode: "rotor" (per-rotor commands, the racing default) | "ctbr"
    # (collective thrust + body rates through the kernel RateController -- the
    # drone-agnostic mode matching an autopilot's offboard body-rate interface).
    action_mode: Literal["rotor", "ctbr"] = "rotor"
    ctbr_rate_max: float = 3.0  # |body-rate setpoint| ceiling [rad/s] (ctbr only)
    # Observation source: "truth" (PhysX state -- the oracle) | "eskf" (noisy
    # IMU/GPS/compass -> batched ESKF: the estimate a deployed policy reads).
    # Reward/termination stay on truth; only the policy's obs switches.
    obs_source: Literal["truth", "eskf"] = "truth"
    # Per-env action-transport latency [physics steps], resampled per episode in
    # [lo, hi]; hi=0 = off. A real offboard loop (ROS 2 + DDS + PX4) is 5-20 ms.
    latency_steps_lo: int = 0
    latency_steps_hi: int = 0
    airframe: str = "sourceone_racer"  # conf/airframe/<name>.yaml (USD + geometry)
    plant: str = ""  # override the airframe motor: "" (spec) | "linear" | "classical"
    max_thrust: float = 0.0  # override per-rotor max thrust [N] (0 = spec)
    # Per-env motor DR (multiplicative uniform half-bands; 0 = off). Resampled at
    # every episode reset, so each env flies a slightly different powertrain.
    dr_max_thrust: float = 0.0  # e.g. 0.1 -> per-env KF in [0.9, 1.1] x nominal
    dr_tau: float = 0.0  # motor time-constant band (classical plant only)
    # Slung-payload rig + wind field (both optional; None = the plain free-flyer).
    payload: PayloadCfg | None = None  # composed at spawn by isaacflight.lab.slung
    wind: WindCfg | None = None  # per-env wind; drag forces on the body + payload


class _EnvEstimator:
    """Batched sensors -> ESKF for the `obs_source="eskf"` observation path.

    `classical_nav`'s Estimator (truth in, estimate out), env-shaped: N filters,
    lazily initialized from the first true state (the KNOWN spawn), row-reset on
    episode respawn. Calibrated-IMU noise (no turn-on bias -- an R-inflated filter
    cannot observe a constant accel bias), a 2 cm position fix every step, a 50 Hz
    compass (yaw is unobservable without one), EskfConfig defaults (R inflated ~5x
    over the injected fix).
    """

    def __init__(self, num_envs: int, device: torch.device | str):
        imu_noise = ImuNoiseConfig(
            accel_turn_on_bias_sigma=0.0, gyro_turn_on_bias_sigma=0.0
        )
        self._imu = Imu(num_envs=num_envs, device=device, noise=imu_noise)
        self._gps = LocalPosition(
            num_envs=num_envs,
            device=device,
            noise=LocalPositionNoiseConfig(pos_std=(0.02, 0.02, 0.02)),
        )
        self._mag = Magnetometer(
            num_envs=num_envs,
            device=device,
            update_rate=50.0,
            noise=MagnetometerNoiseConfig(),
        )
        self._eskf: Eskf | None = None
        self._device = device

    def _ensure(self, true) -> Eskf:
        """Lazy init from the first true state -- the spawn pose the operator knows."""
        if self._eskf is None:
            self._eskf = Eskf(
                position=true.position,
                attitude=true.attitude,
                velocity=true.linear_velocity,
                device=self._device,
            )
        return self._eskf

    def step(self, true, dt: float) -> None:
        """One predict/correct cycle from truth (pre-physics, the sweep's pattern)."""
        eskf = self._ensure(true)
        imu_m = self._imu.update(true, dt)  # rate 0 -> emits every step
        eskf.predict(imu_m.accel, imu_m.gyro, dt)
        gps_m = self._gps.update(true, dt)
        if gps_m is not None:
            eskf.update_position(gps_m.position)
        mag_m = self._mag.update(true, dt)
        if mag_m is not None:
            eskf.update_mag(mag_m.field, self._mag.field_enu)

    def state(self, true):
        """The estimated `State` the policy observes."""
        return self._ensure(true).state()

    def reset(self, env_ids, position, attitude, velocity) -> None:
        """Respawn rows: fresh sensor biases + a filter re-init from the spawn pose."""
        self._imu.reset(env_ids)
        self._gps.reset(env_ids)
        self._mag.reset(env_ids)
        if self._eskf is not None:
            self._eskf.reset(
                env_ids, position=position, attitude=attitude, velocity=velocity
            )


class LabVectorizedEnv(DirectRLEnv):
    """GPU-parallel training over the kernel contracts, hosting the injected Task."""

    cfg: LabVectorizedEnvCfg

    def __init__(self, cfg: LabVectorizedEnvCfg, render_mode: str | None = None, **kw):
        """Build the injected Task, then wire the Vehicle / plant over the env."""
        # Build the Task FIRST so the env's obs width follows it (no hand-sync). A None
        # factory means a task-less subclass (e.g. the classical sweep) that overrides
        # obs/reward/done and sets observation_space itself.
        self._task = None
        if cfg.task_factory is not None:
            self._task = cfg.task_factory(cfg.scene.num_envs, cfg.sim.device)
            obs_dim = getattr(self._task, "OBS_DIM", None)
            if obs_dim is None:
                raise ValueError(
                    f"{type(self._task).__name__} must set OBS_DIM (obs vector width)"
                )
            cfg.observation_space = obs_dim
        # Data-driven airframe: conf/airframe/<name>.yaml -> USD (on the scene) +
        # geometry + motor; env.plant / env.max_thrust override the motor kind / thrust
        # (InstantMotor linear | LaggedMotor classical lag + dW). PhysX integrates.
        # Loaded pre-super (Isaac-free) so the action width follows the rotor count.
        af = load_airframe(cfg.airframe)
        # Spawn the SELECTED airframe's mesh (geometry/mass/inertia come from the
        # same spec below) -- else a non-default cfg.airframe boots the default racer
        # USD under mismatched geometry, tripping the rotor-order assert.
        cfg.robot.spawn.usd_path = af.usd
        if cfg.plant:  # "linear" -> instant, "classical" -> lagged
            if cfg.plant not in {"linear", "classical"}:
                raise ValueError(
                    f"unknown plant '{cfg.plant}' (use 'linear' | 'classical')"
                )
            af.motor.kind = "lagged" if cfg.plant == "classical" else "instant"
        if cfg.max_thrust:  # a fixed override wins over a twr spec
            af.motor.max_thrust, af.motor.twr = cfg.max_thrust, None
        if cfg.action_mode not in {"rotor", "ctbr"}:
            raise ValueError(
                f"unknown action_mode '{cfg.action_mode}' (use 'rotor' | 'ctbr')"
            )
        if cfg.obs_source not in {"truth", "eskf"}:
            raise ValueError(
                f"unknown obs_source '{cfg.obs_source}' (use 'truth' | 'eskf')"
            )
        if cfg.obs_source == "eskf" and cfg.payload is not None:
            raise ValueError(
                "obs_source='eskf' estimates the VEHICLE state only; payload tasks "
                "read payload state the filter does not carry (declared M0 scope)"
            )
        # ctbr: [thrust, p, q, r]; rotor: one command per rotor, from the spec
        cfg.action_space = 4 if cfg.action_mode == "ctbr" else len(af.rotor_x)
        super().__init__(cfg, render_mode, **kw)
        dev = self.device
        # Mass accounting, read live from PhysX (provenance): the rig links must NOT
        # inflate the craft -- a twr motor spec sizes thrust for the DRONE alone.
        masses = self._robot.root_physx_view.get_masses()[0]
        rig_ids = (
            self._robot.find_bodies("cable_.*|payload")[0]
            if cfg.payload is not None
            else []
        )
        self.total_mass = float(masses.sum())
        self.drone_mass = self.total_mass - float(masses[rig_ids].sum())
        pay_ids = (
            self._robot.find_bodies("payload")[0] if cfg.payload is not None else []
        )
        self.payload_mass = float(masses[pay_ids].sum())
        self._quad = build_quadrotor(af, self.num_envs, dev, mass=self.drone_mass)
        self._vehicle = ArticulationVehicle(
            self._robot,
            env_origins=self.scene.env_origins,
            dt=self.cfg.sim.dt,
            body_name="body",
            rotor_xy=self._quad.rotor_offsets,  # assert link order == geometry order
            payload_body_name="payload" if cfg.payload is not None else None,
        )
        self._wind = None
        if cfg.wind is not None:
            self._wind = WindField(cfg.wind, self.num_envs, dev)
        self._payload_cda = cfg.payload.cda if cfg.payload is not None else 0.0
        if cfg.payload is not None and cfg.payload.joint_damping > 0.0:
            # The free-flyer's only DOFs are the cable joints (an arm would scope
            # joint_ids); written once -- PhysX keeps it.
            self._robot.write_joint_damping_to_sim(cfg.payload.joint_damping)
        self._actions = torch.zeros((self.num_envs, cfg.action_space), device=dev)
        self._dr = None
        if cfg.dr_max_thrust or cfg.dr_tau:
            self._dr = MotorDRConfig(max_thrust=cfg.dr_max_thrust, tau=cfg.dr_tau)
        self._rate_ctl = None
        if cfg.action_mode == "ctbr":
            # Rate loop over the geometry's allocation; torque via the LIVE PhysX
            # inertia (provenance). Saturation is explicit at the allocator (the
            # motor's ceiling), not just downstream in the command clamp.
            bid = self._robot.find_bodies("body")[0][0]
            inertia = (
                self._robot.root_physx_view
                .get_inertias()[0, bid]
                .reshape(3, 3)
                .diagonal()
            )
            self._ctbr_inertial = InertialProperties(
                mass=torch.tensor(self.drone_mass), inertia=inertia
            ).to(dev)
            rx, ry = self._quad.rotor_offsets
            alloc = PinvAllocator(rx, ry, thrust_max=self._quad._motor.max_thrust)
            self._rate_ctl = RateController(alloc).to(dev)
        self._delay = None
        if cfg.latency_steps_hi > 0:
            self._delay = ActionDelay(
                self.num_envs,
                cfg.action_space,
                cfg.latency_steps_lo,
                cfg.latency_steps_hi,
                dev,
            )
        self._estimator = None
        if cfg.obs_source == "eskf":
            self._estimator = _EnvEstimator(self.num_envs, dev)

    @property
    def task(self):
        """The injected kernel `Task` (None for a task-less subclass)."""
        return self._task

    def _setup_scene(self):
        self._robot = Articulation(self.cfg.robot)
        self.scene.articulations["robot"] = self._robot
        if self.cfg.payload is not None:
            # Compose the slung rig into the env_0 template: after the vehicle spawn,
            # BEFORE clone_environments, so the rig + joints replicate with the env.
            author_slung_rig(
                self.scene.stage,
                self.scene.env_prim_paths[0] + "/Robot",
                self.cfg.payload,
            )
        ground = sim_utils.GroundPlaneCfg(color=None)  # keep the USD blue grid
        ground.func("/World/ground", ground)
        self.scene.clone_environments(copy_from_source=False)
        dome = sim_utils.DomeLightCfg(intensity=1500.0, color=(0.8, 0.85, 0.92))
        dome.func("/World/Light", dome)  # spawn from the SAME cfg so color applies

    # ------------------------------------------------------------- step pipeline
    def _pre_physics_step(self, actions: torch.Tensor):
        self._actions = actions.clamp(-1.0, 1.0)
        if self._delay is not None:  # the plant sees an OLDER action (transport lag)
            self._actions = self._delay.step(self._actions)
        true = self._vehicle.read_state()
        if self._estimator is not None:  # pre-physics IMU -> predict lands post-physics
            self._estimator.step(true, self.cfg.sim.dt)
        if self._task is not None:
            self._task.pre_step(true)
        self._vehicle.commit_step()  # latch v_before for the accel finite-diff

    def _apply_action(self):
        # Force-at-links: per-rotor thrust at the rotor links (PhysX forms r x F) + the
        # yaw couple on the body -- favored over the deprecated lumped mixing.
        cmds = self._actions
        ctbr_yaw_torque = None
        if self._rate_ctl is not None:
            # ctbr: [thrust_n, p, q, r] -> rate loop -> rotor commands. Thrust is
            # normalized as fraction-of-hover (action 0 = m*g -- the drone-agnostic
            # scaling knob, recorded in the export manifest); rates scale to the
            # ceiling. The motor's inverse curve keeps `thrusts` the one authority
            # (lag / DR still shape what results).
            s = self._vehicle.read_state()
            collective = (self._actions[:, 0] + 1.0) * (self.drone_mass * _GRAVITY)
            rate_sp = self._actions[:, 1:] * self.cfg.ctbr_rate_max
            act = self._rate_ctl.actuation(
                s.angular_velocity, collective, rate_sp, self._ctbr_inertial
            )
            cmds = self._quad.command_for(act.rotor_thrust)
            ctbr_yaw_torque = act.body_torque[:, 2]
        thrust, yaw = self._quad.thrusts(cmds, self.cfg.sim.dt)
        body_torque = torch.zeros((self.num_envs, 3), device=thrust.device)
        body_torque[:, 2] = yaw if ctbr_yaw_torque is None else yaw + ctbr_yaw_torque
        body_force, payload_force = self._environment_forces()
        self._vehicle.apply_actuation(
            Actuation(
                rotor_thrust=thrust,
                body_force=body_force,
                body_torque=body_torque,
                payload_force=payload_force,
            )
        )

    def _environment_forces(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """This step's wind/drag forces: (base body_force FLU, payload_force ENU).

        Advances the wind field one physics step and turns it into drag forces --
        airframe `BodyDrag` against the AIR-relative velocity at the base COM, payload
        bluff-body drag along the relative wind (still air: opposing its motion).
        Subclasses that override `_apply_action` (classical stacks, sweeps) call this
        so their craft feels the same environment as the stock rotor path.
        """
        wind = self._wind.step(self.cfg.sim.dt) if self._wind is not None else None
        body_force = None
        payload_force = None
        if self._quad.has_drag or self._payload_cda > 0.0:
            s = self._vehicle.read_state()
            if self._quad.has_drag:
                v_rel = s.linear_velocity if wind is None else s.linear_velocity - wind
                vel_body = so3.quat_rotate(so3.quat_conjugate(s.attitude), v_rel)
                body_force = self._quad.drag_force(vel_body)
            if self._payload_cda > 0.0 and s.payload_velocity is not None:
                v_rel = (
                    -s.payload_velocity if wind is None else wind - s.payload_velocity
                )
                payload_force = quadratic_drag(v_rel, self._payload_cda)
        return body_force, payload_force

    def _get_observations(self) -> dict:
        # The policy sees the configured source (truth | estimate); reward and
        # termination stay on truth -- privileged training signals, honest obs.
        true = self._vehicle.read_state()
        state = true if self._estimator is None else self._estimator.state(true)
        return {"policy": self._task.observation(state)}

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
        self._vehicle.reset(env_ids)
        self._quad.reset(env_ids)  # no-op for InstantMotor; resets the LaggedMotor
        if self._dr is not None:  # resample this env's powertrain (motor DR)
            self._quad.randomize(env_ids, self._dr)
        if self.cfg.payload is not None:
            # A fresh episode starts hanging at rest: zero the cable DOFs, or the new
            # episode inherits the crash's swing. The free-flyer's only joints ARE the
            # cable's (an arm must scope joint_ids here).
            zeros = torch.zeros(
                (len(env_ids), self._robot.num_joints), device=self.device
            )
            self._robot.write_joint_state_to_sim(zeros, zeros, env_ids=env_ids)
        if self._wind is not None:  # redraw the gust (+ DR steady) for these envs
            self._wind.reset(env_ids)
        spawn = None  # task-less env (sweep) -> falls through to the env-default spawn
        if self._task is not None:
            self._task.reset(env_ids)
            spawn = self._task.initial_state(env_ids)
        if spawn is not None:
            # Task owns the spawn (racing: behind a random gate). ENU-FLU -> Isaac: add
            # env origins, convert the quat xyzw -> wxyz at the boundary.
            pos = spawn["position"] + self.scene.env_origins[env_ids]
            quat_wxyz = conversions.quat_xyzw_to_wxyz(spawn["attitude"])
            pose = torch.cat([pos, quat_wxyz], dim=-1)
            self._robot.write_root_pose_to_sim(pose, env_ids)
            vel = torch.cat(
                [spawn["linear_velocity"], spawn["angular_velocity"]], dim=-1
            )
            self._robot.write_root_velocity_to_sim(vel, env_ids)
            spawn_pos = spawn["position"]  # env-local ENU, xyzw -- kernel frames
            spawn_att = spawn["attitude"]
            spawn_vel = spawn["linear_velocity"]
        else:
            root = self._robot.data.default_root_state[env_ids].clone()
            noise = self.cfg.spawn_noise * (2.0 * torch.rand_like(root[:, :3]) - 1.0)
            root[:, :3] += self.scene.env_origins[env_ids] + noise
            self._robot.write_root_pose_to_sim(root[:, :7], env_ids)
            self._robot.write_root_velocity_to_sim(root[:, 7:], env_ids)
            spawn_pos = root[:, :3] - self.scene.env_origins[env_ids]  # back to local
            spawn_att = conversions.quat_wxyz_to_xyzw(root[:, 3:7])
            spawn_vel = root[:, 7:10]
        if self._delay is not None:  # fresh episode: zero history, redraw the delay
            self._delay.reset(env_ids)
        if self._estimator is not None:  # the filter restarts from the new spawn
            self._estimator.reset(
                env_ids, position=spawn_pos, attitude=spawn_att, velocity=spawn_vel
            )
