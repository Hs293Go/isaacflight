"""rsl_rl VecEnv for the analytical fixed-length MUAV slung-load task."""

from __future__ import annotations

import math

import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv

from muav_dynamics import (
    MuavModelCfg,
    integrate_step,
    pack_control,
    reference,
    rotation_error,
    unpack_control,
    unpack_state,
)


class MuavSlungEnv(VecEnv):
    """Analytical 3-drone payload-pose tracking task with pure PPO control."""

    num_actions = 9

    def __init__(self, num_envs: int, device: str, cfg: MuavModelCfg, seed: int = 42):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cfg = cfg
        self.max_episode_length = cfg.max_episode_length
        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._gen = torch.Generator(device=self.device).manual_seed(seed)
        self.time = torch.zeros(self.num_envs, device=self.device)
        self.state = torch.zeros(self.num_envs, cfg.state_dim, device=self.device)
        self.last_control = torch.zeros(self.num_envs, cfg.action_dim, device=self.device)
        self.total_env_steps = 0
        self._episode_reward = torch.zeros(self.num_envs, device=self.device)
        self._episode_pos_sq = torch.zeros(self.num_envs, device=self.device)
        self._episode_att_sq = torch.zeros(self.num_envs, device=self.device)
        self.reset(torch.arange(self.num_envs, device=self.device))

    def _reset_noise_scale(self) -> float:
        """Ramp reset perturbations from a near-reference start to full noise."""
        progress = min(
            self.total_env_steps / max(self.cfg.reset_curriculum_env_steps, 1), 1.0
        )
        return (
            self.cfg.reset_curriculum_initial_scale
            + (1.0 - self.cfg.reset_curriculum_initial_scale) * progress
        )

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset states near the CCM reference trajectory."""
        if env_ids.numel() == 0:
            return
        k = env_ids.numel()
        noise_scale = self._reset_noise_scale()
        time = self.cfg.episode_length_s * torch.rand(
            k, generator=self._gen, device=self.device
        )
        ref = reference(time, self.cfg)
        st = unpack_state(ref.state)
        vel_noise = noise_scale * self.cfg.init_v_err * (
            2.0 * torch.rand((k, 3, 2), generator=self._gen, device=self.device) - 1.0
        )
        vp_noise = noise_scale * self.cfg.init_vp_err * (
            2.0 * torch.rand((k, 3), generator=self._gen, device=self.device) - 1.0
        )
        omega_noise = noise_scale * self.cfg.init_omega_err * (
            2.0 * torch.rand((k, 3), generator=self._gen, device=self.device) - 1.0
        )
        r_noise = noise_scale * self.cfg.init_r_err * (
            2.0 * torch.rand((k, 3, 2), generator=self._gen, device=self.device) - 1.0
        )
        pos_noise = noise_scale * self.cfg.init_pos_err * (
            2.0 * torch.rand((k, 3), generator=self._gen, device=self.device) - 1.0
        )
        euler_noise = noise_scale * self.cfg.init_euler_err * (
            2.0 * torch.rand((k, 3), generator=self._gen, device=self.device) - 1.0
        )
        from muav_dynamics import euler_xyz_to_matrix, pack_state

        state = pack_state(
            st["cable_velocity"] + vel_noise,
            st["payload_velocity"] + vp_noise,
            st["payload_omega"] + omega_noise,
            st["cable_position"] + r_noise,
            st["payload_position"] + pos_noise,
            st["rotation"] @ euler_xyz_to_matrix(euler_noise),
        )
        self.state[env_ids] = state
        self.time[env_ids] = time
        self.last_control[env_ids] = 0.0
        self.episode_length_buf[env_ids] = 0
        self._episode_reward[env_ids] = 0.0
        self._episode_pos_sq[env_ids] = 0.0
        self._episode_att_sq[env_ids] = 0.0

    def _policy_control(self, actions: torch.Tensor) -> torch.Tensor:
        """Map normalized PPO actions directly to the MUAV control vector."""
        action = actions.clamp(-1.0, 1.0)
        cable_accel = self.cfg.z_action_max * action[:, :6].reshape(-1, 3, 2)
        tension_specific = self.cfg.tau_min + 0.5 * (action[:, 6:9] + 1.0) * (
            self.cfg.tau_max - self.cfg.tau_min
        )
        control = pack_control(cable_accel, tension_specific)
        self.last_control = control
        return control

    def _observation(self) -> torch.Tensor:
        ref = reference(self.time, self.cfg)
        st = unpack_state(self.state)
        ref_st = unpack_state(ref.state)
        cable_vel_err = (
            ref_st["cable_velocity"] - st["cable_velocity"]
        ).reshape(self.num_envs, -1)
        payload_vel_err = ref_st["payload_velocity"] - st["payload_velocity"]
        omega_err = ref_st["payload_omega"] - st["payload_omega"]
        cable_pos_err = (
            ref_st["cable_position"] - st["cable_position"]
        ).reshape(self.num_envs, -1)
        payload_pos_err = ref_st["payload_position"] - st["payload_position"]
        att_err = rotation_error(st["rotation"], ref_st["rotation"])
        r_margin = (
            self.cfg.hard_r_norm - st["cable_position"].norm(dim=-1)
        )
        return torch.cat(
            [
                cable_vel_err,
                payload_vel_err,
                omega_err,
                cable_pos_err,
                payload_pos_err,
                att_err,
                ref_st["payload_position"],
                ref_st["payload_velocity"],
                ref_st["rotation"].reshape(self.num_envs, -1),
                r_margin,
            ],
            dim=-1,
        )

    def get_observations(self) -> TensorDict:
        """Return the single policy/critic observation group."""
        return TensorDict(
            {"policy": self._observation()},
            batch_size=[self.num_envs],
            device=self.device,
        )

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        """Apply PPO's direct MUAV commands and integrate one analytical step."""
        control = self._policy_control(actions)
        self.state = integrate_step(self.state, control, self.cfg)
        self.time += self.cfg.dt
        self.episode_length_buf += 1
        self.total_env_steps += self.num_envs

        st = unpack_state(self.state)
        ref = reference(self.time, self.cfg)
        ref_st = unpack_state(ref.state)
        pos_err_vec = ref_st["payload_position"] - st["payload_position"]
        pos_err = pos_err_vec.norm(dim=-1)
        att_err_vec = rotation_error(st["rotation"], ref_st["rotation"])
        att_err = att_err_vec.norm(dim=-1)
        vel_err = (ref_st["payload_velocity"] - st["payload_velocity"]).norm(dim=-1)
        omega_err = (ref_st["payload_omega"] - st["payload_omega"]).norm(dim=-1)
        cable_err = (
            ref_st["cable_position"] - st["cable_position"]
        ).norm(dim=-1).mean(dim=-1)
        cable_vel_err = (
            ref_st["cable_velocity"] - st["cable_velocity"]
        ).norm(dim=-1).mean(dim=-1)
        r_norm = st["cable_position"].norm(dim=-1)
        proximity = torch.exp(-pos_err / 0.6)
        attitude_precision = torch.exp(-att_err / 0.35)
        ctrl = unpack_control(self.last_control)
        tau_center = 0.5 * (self.cfg.tau_min + self.cfg.tau_max)
        tau_scale = max(0.5 * (self.cfg.tau_max - self.cfg.tau_min), 1e-6)
        effort = ctrl["cable_accel"].square().sum(dim=(-1, -2)) / max(
            self.cfg.z_action_max**2, 1e-6
        ) + ((ctrl["tension_specific"] - tau_center) / tau_scale).square().sum(
            dim=-1
        )
        reward = (
            3.0 * proximity
            + 2.5 * attitude_precision
            - 1.50 * pos_err
            - 1.00 * att_err
            - 0.20 * vel_err
            - 0.20 * omega_err
            - 0.35 * cable_err
            - 0.15 * cable_vel_err
            - 0.05 * effort
        )
        finite = torch.isfinite(self.state).all(dim=-1)
        unsafe_r = (r_norm >= self.cfg.hard_r_norm).any(dim=-1)
        payload_bad = pos_err >= self.cfg.max_payload_error
        omega_bad = st["payload_omega"].norm(dim=-1) >= self.cfg.max_omega_norm
        terminated = unsafe_r | payload_bad | omega_bad | ~finite
        timed_out = self.episode_length_buf >= self.max_episode_length
        dones = terminated | timed_out
        reward = torch.where(terminated, torch.full_like(reward, -20.0), reward)

        self._episode_reward += reward
        self._episode_pos_sq += pos_err.square()
        self._episode_att_sq += att_err.square()
        extras: dict = {
            "time_outs": timed_out,
            "payload_err": pos_err,
            "attitude_err": att_err,
            "max_r": r_norm.max(dim=-1).values,
        }
        done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel():
            steps = self.episode_length_buf[done_ids].float().clamp_min(1.0)
            extras["log"] = {
                "reward": self._episode_reward[done_ids] / steps,
                "payload_rms": torch.sqrt(self._episode_pos_sq[done_ids] / steps),
                "attitude_rms": torch.sqrt(self._episode_att_sq[done_ids] / steps),
                "max_r": r_norm.max(dim=-1).values[done_ids],
                "survived": timed_out[done_ids].float(),
            }
            self.reset(done_ids)
        return self.get_observations(), reward, dones, extras

    def close(self) -> None:
        """No external simulator resources are owned by the analytical env."""
