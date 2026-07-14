"""rsl_rl VecEnv for analytical variable-length slung-load PPO."""

from __future__ import annotations

import math

import torch
from tensordict import TensorDict

from rsl_rl.env import VecEnv

from dynamics import LengthPdL1, ModelCfg, cable_direction, filter_z_cbf, reference


class SimplifiedSlungEnv(VecEnv):
    """GPU/CPU-batched integration of the paper's decoupled simplified system."""

    num_actions = 3  # z_x, z_y, normalized tau/m_p

    def __init__(self, num_envs: int, device: str, cfg: ModelCfg, seed: int = 42):
        self.num_envs = int(num_envs)
        self.device = torch.device(device)
        self.cfg = cfg
        self.max_episode_length = cfg.max_episode_length
        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._gen = torch.Generator(device=self.device).manual_seed(seed)
        n = self.num_envs
        dev = self.device
        self.r = torch.zeros(n, 2, device=dev)
        self.r_dot = torch.zeros(n, 2, device=dev)
        self.length = torch.zeros(n, device=dev)
        self.length_rate = torch.zeros(n, device=dev)
        self.payload_position = torch.zeros(n, 3, device=dev)
        self.payload_velocity = torch.zeros(n, 3, device=dev)
        self.phase = torch.zeros(n, device=dev)
        self.length_disturbance = torch.zeros(n, device=dev)
        self.z_nominal = torch.zeros(n, 2, device=dev)
        self.z_safe = torch.zeros(n, 2, device=dev)
        self.tau_accel = torch.full((n,), cfg.gravity, device=dev)
        self.f_parallel = torch.zeros(n, device=dev)
        self.cbf_intervention = torch.zeros(n, device=dev)
        self.cbf_infeasible = torch.zeros(n, dtype=torch.bool, device=dev)
        self._episode_reward = torch.zeros(n, device=dev)
        self._episode_payload_sq = torch.zeros(n, device=dev)
        self._episode_cbf_steps = torch.zeros(n, device=dev)
        self._length_ctl = LengthPdL1(n, self.device, cfg)
        self.reset(torch.arange(n, device=dev))

    def reset(self, env_ids: torch.Tensor) -> None:
        """Randomize phase and initialize near its dynamically feasible state."""
        if env_ids.numel() == 0:
            return
        cfg = self.cfg
        k = env_ids.numel()
        phase = 2.0 * math.pi * torch.rand(k, generator=self._gen, device=self.device)
        self.phase[env_ids] = phase
        ref = reference(phase, cfg)
        gravity = ref.acceleration.new_tensor([0.0, 0.0, -cfg.gravity])
        required = ref.acceleration - gravity
        n_ref = required / required.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        r = n_ref[:, :2] + 0.03 * torch.randn(
            (k, 2), generator=self._gen, device=self.device
        )
        scale = (0.35 / r.norm(dim=-1, keepdim=True).clamp_min(1e-6)).clamp(max=1.0)
        self.r[env_ids] = r * scale
        self.r_dot[env_ids] = 0.03 * torch.randn(
            (k, 2), generator=self._gen, device=self.device
        )
        self.length[env_ids] = ref.length + 0.03 * torch.randn(
            k, generator=self._gen, device=self.device
        )
        self.length_rate[env_ids] = ref.length_rate
        self.payload_position[env_ids] = ref.position + 0.08 * torch.randn(
            (k, 3), generator=self._gen, device=self.device
        )
        self.payload_velocity[env_ids] = ref.velocity + 0.05 * torch.randn(
            (k, 3), generator=self._gen, device=self.device
        )
        self.length_disturbance[env_ids] = cfg.length_disturbance_max * (
            2.0 * torch.rand(k, generator=self._gen, device=self.device) - 1.0
        )
        self.z_nominal[env_ids] = 0.0
        self.z_safe[env_ids] = 0.0
        self.tau_accel[env_ids] = cfg.gravity
        self.f_parallel[env_ids] = 0.0
        self.cbf_intervention[env_ids] = 0.0
        self.cbf_infeasible[env_ids] = False
        self.episode_length_buf[env_ids] = 0
        self._episode_reward[env_ids] = 0.0
        self._episode_payload_sq[env_ids] = 0.0
        self._episode_cbf_steps[env_ids] = 0.0
        self._length_ctl.reset(env_ids, self.length_rate[env_ids])

    def _observation(self) -> torch.Tensor:
        ref = reference(self.phase, self.cfg)
        pos_err = ref.position - self.payload_position
        vel_err = ref.velocity - self.payload_velocity
        length_err = (ref.length - self.length)[:, None]
        length_rate_err = (ref.length_rate - self.length_rate)[:, None]
        margin = (
            self.cfg.hard_radius - self.r.norm(dim=-1)
        )[:, None]
        return torch.cat(
            [
                pos_err,
                vel_err,
                ref.acceleration,
                self.r,
                self.r_dot,
                length_err,
                length_rate_err,
                self.length[:, None],
                self.length_rate[:, None],
                self.f_parallel[:, None],
                self.z_safe,
                self.tau_accel[:, None],
                margin,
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
        """Filter actions, integrate one analytical step, score, and autoreset."""
        cfg = self.cfg
        action = actions.clamp(-1.0, 1.0)
        self.z_nominal = cfg.z_max * action[:, :2]
        self.z_safe, self.cbf_intervention, self.cbf_infeasible = filter_z_cbf(
            self.r, self.r_dot, self.z_nominal, cfg
        )
        self.tau_accel = cfg.tau_accel_min + 0.5 * (action[:, 2] + 1.0) * (
            cfg.tau_accel_max - cfg.tau_accel_min
        )
        ref_before = reference(self.phase, cfg)
        self.f_parallel = self._length_ctl.command(
            self.length, self.length_rate, ref_before
        )

        # Semi-implicit Euler is stable for the double-integrator channels and keeps
        # every operation batch-native.  These are exactly Eq. (Simplified_system).
        self.r_dot += cfg.dt * self.z_safe
        self.r += cfg.dt * self.r_dot
        length_accel = self.f_parallel + self.length_disturbance
        self.length_rate += cfg.dt * length_accel
        self.length += cfg.dt * self.length_rate
        gravity = self.payload_position.new_tensor([0.0, 0.0, -cfg.gravity])
        payload_accel = gravity + cable_direction(self.r) * self.tau_accel[:, None]
        self.payload_velocity += cfg.dt * payload_accel
        self.payload_position += cfg.dt * self.payload_velocity
        self.phase += cfg.dt * (2.0 * math.pi / cfg.lap_s)
        self.episode_length_buf += 1

        ref = reference(self.phase, cfg)
        pos_err = (ref.position - self.payload_position).norm(dim=-1)
        vel_err = (ref.velocity - self.payload_velocity).norm(dim=-1)
        length_err = (ref.length - self.length).abs()
        r_norm = self.r.norm(dim=-1)
        proximity = torch.exp(-pos_err / 0.4)
        precision = torch.exp(-pos_err / 0.08)
        reward = (
            0.5
            + 4.0 * proximity
            + 3.0 * precision
            - 0.12 * vel_err
            - 0.4 * length_err
            - 0.10 * r_norm.square()
            - 0.002 * self.z_safe.square().sum(dim=-1)
            - 0.04 * self.cbf_intervention
        )

        finite = (
            torch.isfinite(self.r).all(dim=-1)
            & torch.isfinite(self.payload_position).all(dim=-1)
            & torch.isfinite(self.length)
        )
        unsafe = r_norm >= cfg.hard_radius
        length_bad = (self.length <= cfg.length_min) | (self.length >= cfg.length_max)
        payload_bad = (self.payload_position[:, 2] < 0.1) | (pos_err > 4.0)
        terminated = unsafe | length_bad | payload_bad | ~finite
        timed_out = self.episode_length_buf >= self.max_episode_length
        dones = terminated | timed_out
        reward = torch.where(terminated, torch.full_like(reward, -5.0), reward)

        self._episode_reward += reward
        self._episode_payload_sq += pos_err.square()
        self._episode_cbf_steps += (self.cbf_intervention > 1e-5).float()
        extras: dict = {
            "time_outs": timed_out,
            "payload_err": pos_err,
            "r_norm": r_norm,
            "cbf_intervention": self.cbf_intervention,
        }
        done_ids = dones.nonzero(as_tuple=False).squeeze(-1)
        if done_ids.numel():
            steps = self.episode_length_buf[done_ids].float().clamp_min(1.0)
            extras["log"] = {
                "reward": self._episode_reward[done_ids] / steps,
                "payload_rms": torch.sqrt(
                    self._episode_payload_sq[done_ids] / steps
                ),
                "max_r": r_norm[done_ids],
                "cbf_fraction": self._episode_cbf_steps[done_ids] / steps,
                "survived": timed_out[done_ids].float(),
            }
            self.reset(done_ids)
        return self.get_observations(), reward, dones, extras

    def close(self) -> None:
        """No external simulator resources are owned by the analytical env."""
