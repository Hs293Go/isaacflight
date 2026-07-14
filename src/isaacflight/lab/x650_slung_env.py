"""Isaac Lab PPO environment for the X650 active-cable slung payload."""

from __future__ import annotations

import math

import torch
from isaaclab.utils import configclass

from isaacflight import (
    Actuation,
    CablePdL1Controller,
    IdentifiedLaggedMotor,
    VariableLengthPayloadCfg,
    so3,
)
from isaacflight.lab.runner import LabVectorizedEnv, LabVectorizedEnvCfg


@configclass
class X650VariableSlungEnvCfg(LabVectorizedEnvCfg):
    """X650 environment configuration with loaded-hover residual actions."""

    motor_action_span: float = 0.25


class X650VariableSlungEnv(LabVectorizedEnv):
    """Rotor-level PPO with a separate PD+L1 prismatic-winch controller.

    PPO commands the four identified X650 motors. The winch is not an action: its
    retracting effort follows the task's cable reference through the independent
    controller. Motor lag advances at every PhysX substep while the PPO action and
    winch effort are held across ``cfg.decimation`` substeps.
    """

    cfg: X650VariableSlungEnvCfg

    def __init__(self, cfg: X650VariableSlungEnvCfg, render_mode=None, **kwargs):
        if not isinstance(cfg.payload, VariableLengthPayloadCfg):
            raise ValueError("X650VariableSlungEnv needs VariableLengthPayloadCfg")
        if cfg.task_factory is None:
            raise ValueError("X650VariableSlungEnv needs VariableCableTrackTask")
        if not 0.0 < cfg.motor_action_span <= 1.0:
            raise ValueError("motor_action_span must be in (0, 1]")
        control_dt = cfg.sim.dt * cfg.decimation
        self._length_controller = CablePdL1Controller(
            cfg.scene.num_envs,
            cfg.sim.device,
            control_dt,
            cfg.payload.hanging_mass,
        )
        self._previous_policy_action = torch.zeros(
            cfg.scene.num_envs, 4, device=cfg.sim.device
        )
        self._policy_increment = torch.zeros(
            cfg.scene.num_envs, device=cfg.sim.device
        )
        super().__init__(cfg, render_mode, **kwargs)
        motor = self._quad.motor
        if not isinstance(motor, IdentifiedLaggedMotor):
            raise ValueError("X650 PPO needs IdentifiedLaggedMotor")
        loaded_hover_thrust = self.total_mass * 9.81 / self.cfg.action_space
        self._hover_motor_action = motor.action_for_thrust(loaded_hover_thrust)
        motor.set_reset_action(self._hover_motor_action)
        self._joint_effort = torch.zeros(
            self.num_envs, self._robot.num_joints, device=self.device
        )
        if len(self._vehicle.rotor_joint_ids) != self.cfg.action_space:
            raise ValueError("X650 rotor links must each have a revolute visual joint")
        self._visual_speed = torch.zeros(
            self.num_envs, self.cfg.action_space, device=self.device
        )
        self._winch_force = torch.zeros(self.num_envs, device=self.device)
        self._desired_length_accel = torch.zeros(
            self.num_envs, device=self.device
        )

    def _pre_physics_step(self, actions: torch.Tensor):
        action = actions.clamp(-1.0, 1.0)
        self._policy_increment = (action - self._previous_policy_action).square().sum(
            dim=-1
        )
        self._previous_policy_action.copy_(action)
        self._actions = action
        state = self._vehicle.read_state()
        self._task.pre_step(state)
        ref = self._task.reference()
        cable = state.position - state.payload_position
        cable_vertical = cable[:, 2] / cable.norm(dim=-1).clamp_min(1e-6)
        self._winch_force, self._desired_length_accel = (
            self._length_controller.command(
                state.cable_length,
                state.cable_velocity,
                ref.length,
                ref.length_rate,
                ref.length_acceleration,
                cable_vertical,
            )
        )
        self._vehicle.commit_step()

    def _apply_action(self):
        # PPO commands a bounded residual around the nonzero loaded-hover rotor
        # operating point. This preserves authority without exposing the entire
        # idle-to-full experimental curve to initial policy noise.
        motor_action = self._hover_motor_action + (
            self.cfg.motor_action_span * self._actions
        )
        thrust, yaw = self._quad.thrusts(motor_action, self.cfg.sim.dt)
        body_torque = torch.zeros((self.num_envs, 3), device=self.device)
        body_torque[:, 2] = yaw
        body_force, payload_force = self._environment_forces()
        self._joint_effort.zero_()
        # Match Pegasus's visual cap while sourcing motion from the same lagged
        # experimental rotor state that generates thrust. The joint-id order was
        # resolved from each force-at-links rotor body, so it cannot silently swap.
        motor = self._quad.motor
        if not isinstance(motor, IdentifiedLaggedMotor):
            raise RuntimeError("X650 visual speed needs IdentifiedLaggedMotor")
        visual_speed = motor.rotor_speed.clamp(max=100.0)
        # Quadrotor's yaw signs enter a leading-minus reaction-torque convention;
        # physical propeller spin is therefore the opposite sign (Pegasus rot_dir).
        visual_speed = -visual_speed * self._quad.rotor_directions
        self._visual_speed.copy_(visual_speed)
        self._robot.write_joint_velocity_to_sim(
            visual_speed, joint_ids=self._vehicle.rotor_joint_ids
        )
        # The authored winch coordinate is extension-positive; the controller's
        # positive force convention is retracting.
        self._joint_effort[:, self._vehicle.winch_joint_id] = -self._winch_force
        self._vehicle.apply_actuation(
            Actuation(
                rotor_thrust=thrust,
                body_force=body_force,
                body_torque=body_torque,
                joint_effort=self._joint_effort,
                payload_force=payload_force,
            )
        )

    def _get_observations(self) -> dict[str, torch.Tensor]:
        base = self._task.observation(self._vehicle.read_state())
        motor = self._quad.motor_state
        if motor is None:
            raise RuntimeError("X650 PPO requires the identified motor state")
        obs = torch.cat([base, motor], dim=-1)
        if obs.shape[-1] != self.cfg.observation_space:
            raise RuntimeError(
                f"observation width {obs.shape[-1]} != {self.cfg.observation_space}"
            )
        return {"policy": obs}

    def _get_rewards(self) -> torch.Tensor:
        base = self._task.reward(self._vehicle.read_state())
        action_cost = 0.005 * self._actions.square().sum(dim=-1)
        increment_cost = 0.01 * self._policy_increment
        return base - action_cost - increment_cost

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        # The trajectory owns the reset cable length. The generic runner resets the
        # rig to its nominal extension; replace that one DOF after task phase
        # randomization so the payload and root poses satisfy the same reference.
        ref = self._task.reference()
        zeros = torch.zeros(
            (len(env_ids), self._robot.num_joints), device=self.device
        )
        joint_pos = zeros.clone()
        # PhysX chooses rod_a as the articulation root. At the authored hanging
        # configuration rod_a is 180 degrees about X from the upright X650 body.
        # Preserve that relative spherical-joint coordinate explicitly; zeroing all
        # three hook coordinates makes the body follow rod_a and appear upside down.
        hook_ids = self._robot.find_joints("joint_hook:.*")[0]
        joint_pos[:, hook_ids[0]] = math.pi
        extension = (
            ref.length[env_ids] - self.cfg.payload.minimum_length
        ).clamp(0.0, self.cfg.payload.max_extension)
        joint_pos[:, self._vehicle.winch_joint_id] = extension
        self._robot.write_joint_state_to_sim(joint_pos, zeros, env_ids=env_ids)
        # x650.usd's outer articulation-root schema causes PhysX to select rod_a as
        # the reduced-coordinate root after composing the rig. Pose that root at the
        # proximal rod center while State is read from the explicit drone body link.
        # The rod's local +Z points down the cable; its 180-deg local-X offset makes
        # the connected drone body recover the task attitude at zero hook angle.
        spawn = self._task.initial_state(env_ids)
        ref_direction = spawn["position"] - ref.position[env_ids]
        ref_direction /= ref_direction.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        rod_position = spawn["position"] - (
            0.5 * self.cfg.payload.rod_a_length * ref_direction
        )
        down = spawn["attitude"].new_tensor([1.0, 0.0, 0.0, 0.0])
        down = down.expand(len(env_ids), 4)
        rod_attitude = so3.quat_multiply(spawn["attitude"], down)
        pose = torch.cat(
            [
                rod_position + self.scene.env_origins[env_ids],
                rod_attitude[:, [3, 0, 1, 2]],
            ],
            dim=-1,
        )
        self._robot.write_root_pose_to_sim(pose, env_ids)
        root_velocity = torch.cat(
            [spawn["linear_velocity"], torch.zeros_like(spawn["angular_velocity"])],
            dim=-1,
        )
        self._robot.write_root_velocity_to_sim(root_velocity, env_ids)
        rate = torch.zeros(len(env_ids), device=self.device)
        self._length_controller.reset(env_ids, rate)
        self._previous_policy_action[env_ids] = 0.0
        self._policy_increment[env_ids] = 0.0
        self._visual_speed[env_ids] = 0.0
