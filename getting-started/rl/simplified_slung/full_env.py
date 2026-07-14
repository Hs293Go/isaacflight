"""Full physical-input analytical slung-load environment.

Unlike ``env.py``, PPO does not command the substituted effective inputs.  It
commands bounded residuals around the nonzero hover values of
``lift_specific=f_L/m_q`` and ``tension_specific=tau/m_p``.  The length PD+L1
loop supplies the nominal tension needed for its desired radial acceleration.
"""

from __future__ import annotations

import math

import torch

from dynamics import (
    ModelCfg,
    cable_terms,
    filter_z_cbf,
    full_accelerations,
    reference,
)
from env import SimplifiedSlungEnv


class FullSlungEnv(SimplifiedSlungEnv):
    """PPO over physical lift and tension residuals in the full equations."""

    num_actions = 4  # delta lift-specific ENU (3), delta tension-specific (1)

    def __init__(self, num_envs: int, device: str, cfg: ModelCfg, seed: int = 42):
        super().__init__(num_envs, device, cfg, seed)
        self.lift_specific = torch.zeros(num_envs, 3, device=self.device)
        self.lift_specific[:, 2] = self.hover_lift_specific
        self.tension_specific = torch.full(
            (num_envs,), cfg.gravity, device=self.device
        )
        self.lift_residual = torch.zeros(num_envs, 3, device=self.device)
        self.tension_residual = torch.zeros(num_envs, device=self.device)
        self.input_saturation = torch.zeros(num_envs, device=self.device)

    @property
    def hover_lift_specific(self) -> float:
        """Hover ``f_L/m_q`` magnitude, including payload weight."""
        cfg = self.cfg
        return (cfg.payload_mass + cfg.drone_mass) / cfg.drone_mass * cfg.gravity

    def reset(self, env_ids: torch.Tensor) -> None:
        """Reset common state plus full-input histories when already allocated."""
        super().reset(env_ids)
        if hasattr(self, "lift_specific"):
            self.lift_specific[env_ids] = 0.0
            self.lift_specific[env_ids, 2] = self.hover_lift_specific
            self.tension_specific[env_ids] = self.cfg.gravity
            self.lift_residual[env_ids] = 0.0
            self.tension_residual[env_ids] = 0.0
            self.input_saturation[env_ids] = 0.0

    def _observation(self) -> torch.Tensor:
        """Append realized physical inputs to the common reduced-state observation."""
        common = super()._observation()
        if not hasattr(self, "lift_specific"):
            return common
        return torch.cat(
            [common, self.lift_specific, self.tension_specific[:, None]], dim=-1
        )

    def _bounded_inputs(
        self, action: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Map normalized PPO actions to hover-relative physical inputs."""
        cfg = self.cfg
        hover_f = self.hover_lift_specific
        scales = action.new_tensor(
            [
                cfg.force_variation_xy * hover_f,
                cfg.force_variation_xy * hover_f,
                cfg.force_variation_z * hover_f,
            ]
        )
        self.lift_residual = action[:, :3] * scales
        lift_nominal = self.lift_residual.clone()
        lift_nominal[:, 2] += hover_f

        terms = cable_terms(self.r, self.r_dot, self.length, self.length_rate)
        mass_ratio = (cfg.payload_mass + cfg.drone_mass) / cfg.drone_mass
        # Solve the full radial equation for the nominal tension that realizes the
        # independent PD+L1 length command. At hover this is exactly tau/m_p = g.
        tension_base = (
            terms.length_drift
            + (terms.direction * lift_nominal).sum(dim=-1)
            - self.f_parallel
        ) / mass_ratio
        tension_scale = cfg.tension_variation * cfg.gravity
        self.tension_residual = action[:, 3] * tension_scale
        tension = tension_base + self.tension_residual
        tension = tension.clamp(
            (1.0 - cfg.tension_variation) * cfg.gravity,
            (1.0 + cfg.tension_variation) * cfg.gravity,
        )
        return lift_nominal, tension

    def step(self, actions: torch.Tensor):
        """Integrate one full-system step using bounded physical residual actions."""
        cfg = self.cfg
        action = actions.clamp(-1.0, 1.0)
        lift_previous = self.lift_specific.clone()
        tension_previous = self.tension_specific.clone()
        ref_before = reference(self.phase, cfg)
        self.f_parallel = self._length_ctl.command(
            self.length, self.length_rate, ref_before
        )
        lift_nominal, tension = self._bounded_inputs(action)

        z_nominal, _l_accel, _p_accel, terms = full_accelerations(
            self.r,
            self.r_dot,
            self.length,
            self.length_rate,
            lift_nominal,
            tension,
            cfg,
        )
        self.z_nominal = z_nominal
        self.z_safe, self.cbf_intervention, self.cbf_infeasible = filter_z_cbf(
            self.r,
            self.r_dot,
            self.z_nominal,
            cfg,
            z_max=cfg.full_z_max,
        )
        # Preserve the policy's physical lift component along the cable. Correct
        # only its transverse component so the resulting actual r_ddot is z_safe.
        transverse = self.z_safe - terms.transverse_drift
        lift_perp = self.length[:, None] * (
            terms.matrix_b @ transverse[:, :, None]
        ).squeeze(-1)
        lift_parallel = (
            (terms.direction * lift_nominal).sum(dim=-1)[:, None]
            * terms.direction
        )
        lift_unbounded = lift_perp + lift_parallel
        hover_f = self.hover_lift_specific
        xy_limit = cfg.force_variation_xy * hover_f
        z_lo = (1.0 - cfg.force_variation_z) * hover_f
        z_hi = (1.0 + cfg.force_variation_z) * hover_f
        self.lift_specific = lift_unbounded.clone()
        self.lift_specific[:, :2].clamp_(-xy_limit, xy_limit)
        self.lift_specific[:, 2].clamp_(z_lo, z_hi)
        self.input_saturation = (
            self.lift_specific - lift_unbounded
        ).norm(dim=-1)
        self.tension_specific = tension
        z_actual, length_accel, payload_accel, _ = full_accelerations(
            self.r,
            self.r_dot,
            self.length,
            self.length_rate,
            self.lift_specific,
            self.tension_specific,
            cfg,
        )
        self.z_safe = z_actual

        self.r_dot += cfg.dt * z_actual
        self.r += cfg.dt * self.r_dot
        self.length_rate += cfg.dt * (
            length_accel + self.length_disturbance
        )
        self.length += cfg.dt * self.length_rate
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
        residual_cost = (
            self.lift_residual.square().sum(dim=-1)
            / self.hover_lift_specific**2
            + self.tension_residual.square() / cfg.gravity**2
        )
        increment_cost = (
            (self.lift_specific - lift_previous).square().sum(dim=-1)
            / self.hover_lift_specific**2
            + (self.tension_specific - tension_previous).square()
            / cfg.gravity**2
        )
        reward = (
            0.5
            + 4.0 * proximity
            + 3.0 * precision
            - 0.12 * vel_err
            - 0.4 * length_err
            - 0.10 * r_norm.square()
            - 0.01 * residual_cost
            - 0.08 * increment_cost
            - 0.04 * self.cbf_intervention
            - 0.04 * self.input_saturation
        )
        finite = (
            torch.isfinite(self.r).all(dim=-1)
            & torch.isfinite(self.payload_position).all(dim=-1)
            & torch.isfinite(self.length)
        )
        unsafe = r_norm >= cfg.hard_radius
        length_bad = (self.length <= cfg.length_min) | (
            self.length >= cfg.length_max
        )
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
            "lift_specific": self.lift_specific,
            "tension_specific": self.tension_specific,
            "input_saturation": self.input_saturation,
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
