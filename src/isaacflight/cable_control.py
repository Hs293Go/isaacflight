"""Batched active-cable PD + filtered L1-style disturbance compensation."""

from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class CableControllerCfg:
    """Active-winch gains and physical force limit."""

    kp: float = 20.0
    kd: float = 9.0
    acceleration_limit: float = 12.0
    adaptation_rate: float = 25.0
    filter_bandwidth: float = 12.0
    disturbance_limit: float = 10.0
    force_limit: float = 15.0
    gravity: float = 9.81


class CablePdL1Controller:
    """Length PD plus a filtered matched-acceleration disturbance estimate.

    The controller returns positive *retracting* force [N].  It treats the distal
    rod plus payload as the hanging mass and uses ``m*g*n_z`` feed-forward.  Model
    mismatch from pivot acceleration, rod inertia, and joint compliance enters the
    measured length-acceleration residual and is handled by the bounded filtered
    adaptive state.
    """

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        dt: float,
        hanging_mass: float,
        cfg: CableControllerCfg | None = None,
    ):
        """Allocate controller state for ``num_envs`` independent winches."""
        self.cfg = cfg or CableControllerCfg()
        self.dt = float(dt)
        self.hanging_mass = float(hanging_mass)
        self.d_hat = torch.zeros(num_envs, device=device)
        self.d_filtered = torch.zeros(num_envs, device=device)
        self.previous_rate = torch.zeros(num_envs, device=device)
        self.previous_accel_command = torch.zeros(num_envs, device=device)

    def reset(
        self, env_ids: torch.Tensor | None, length_rate: torch.Tensor
    ) -> None:
        """Clear estimator memory and latch the current extension rate."""
        idx = slice(None) if env_ids is None else env_ids
        self.d_hat[idx] = 0.0
        self.d_filtered[idx] = 0.0
        self.previous_rate[idx] = length_rate
        self.previous_accel_command[idx] = 0.0

    def command(
        self,
        length: torch.Tensor,
        length_rate: torch.Tensor,
        reference_length: torch.Tensor,
        reference_rate: torch.Tensor,
        reference_acceleration: torch.Tensor,
        cable_vertical: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(retract_force_N, desired_length_acceleration)``."""
        cfg = self.cfg
        measured_accel = (length_rate - self.previous_rate) / self.dt
        prediction_error = (
            measured_accel - self.previous_accel_command - self.d_hat
        )
        self.d_hat += self.dt * cfg.adaptation_rate * prediction_error
        self.d_hat.clamp_(-cfg.disturbance_limit, cfg.disturbance_limit)
        alpha = min(self.dt * cfg.filter_bandwidth, 1.0)
        self.d_filtered += alpha * (self.d_hat - self.d_filtered)
        desired_accel = (
            reference_acceleration
            - cfg.kp * (length - reference_length)
            - cfg.kd * (length_rate - reference_rate)
            - self.d_filtered
        ).clamp(-cfg.acceleration_limit, cfg.acceleration_limit)
        # l is extension-positive. Gravity extends along n while positive winch
        # force retracts, hence l_ddot ~= g*n_z - F/m.
        force = self.hanging_mass * (
            cfg.gravity * cable_vertical - desired_accel
        )
        force = force.clamp(0.0, cfg.force_limit)
        self.previous_rate.copy_(length_rate)
        self.previous_accel_command.copy_(desired_accel)
        return force, desired_accel
