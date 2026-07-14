"""Batched reduced slung-load equations from the JGCD support document.

This downstream research prototype intentionally integrates the analytical model
instead of the isaacflight PhysX plant.  The state is
``[r(2), r_dot(2), l, l_dot, x_p(3), v_p(3)]``.  A separate scalar PD + L1-style
matched-disturbance loop controls cable length, while PPO requests the effective
inputs ``[z(2), tau/m_p]``.  A relative-degree-two CBF filters ``z`` before it
reaches the equations.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass
class ModelCfg:
    """Numerical, safety, and task parameters for the reduced model."""

    dt: float = 0.02
    gravity: float = 9.81
    payload_mass: float = 0.3
    drone_mass: float = 0.472
    episode_length_s: float = 12.0
    radius: float = 1.0
    altitude: float = 1.5
    lap_s: float = 8.0
    trajectory: str = "circle"
    figure8_tilt_deg: float = 25.0
    vertical_amplitude: float = 0.15
    length_nominal: float = 1.0
    length_amplitude: float = 0.25
    length_min: float = 0.6
    length_max: float = 1.4
    length_kp: float = 20.0
    length_kd: float = 9.0
    length_accel_max: float = 8.0
    l1_adaptation_rate: float = 25.0
    l1_filter_bandwidth: float = 12.0
    l1_disturbance_limit: float = 3.0
    length_disturbance_max: float = 0.5
    z_max: float = 8.0
    full_z_max: float = 2.5
    tau_accel_min: float = 2.0
    tau_accel_max: float = 16.0
    cbf_radius: float = 0.65
    hard_radius: float = 0.70
    cbf_k1: float = 3.0
    cbf_k2: float = 3.0
    force_variation_xy: float = 0.35
    force_variation_z: float = 0.25
    tension_variation: float = 0.30

    @property
    def max_episode_length(self) -> int:
        """Maximum number of integration steps per episode."""
        return round(self.episode_length_s / self.dt)


@dataclass
class Reference:
    """Payload and cable reference and their analytical derivatives."""

    position: torch.Tensor
    velocity: torch.Tensor
    acceleration: torch.Tensor
    length: torch.Tensor
    length_rate: torch.Tensor
    length_acceleration: torch.Tensor


def reference(phase: torch.Tensor, cfg: ModelCfg) -> Reference:
    """Evaluate the closed payload path and cable schedule at ``phase``."""
    w = 2.0 * math.pi / cfg.lap_s
    c, s = torch.cos(phase), torch.sin(phase)
    c2, s2 = torch.cos(2.0 * phase), torch.sin(2.0 * phase)
    if cfg.trajectory == "circle":
        pos = torch.stack(
            [
                cfg.radius * c,
                cfg.radius * s,
                cfg.altitude + cfg.vertical_amplitude * s2,
            ],
            dim=-1,
        )
        vel = torch.stack(
            [
                -cfg.radius * w * s,
                cfg.radius * w * c,
                2.0 * w * cfg.vertical_amplitude * c2,
            ],
            dim=-1,
        )
        acc = torch.stack(
            [
                -cfg.radius * w**2 * c,
                -cfg.radius * w**2 * s,
                -4.0 * w**2 * cfg.vertical_amplitude * s2,
            ],
            dim=-1,
        )
    elif cfg.trajectory == "tilted_figure8":
        # Gerono lemniscate (u, v) = (R sin(theta), R/2 sin(2 theta)),
        # embedded in a plane obtained by rotating its v-axis about world x.
        tilt = math.radians(cfg.figure8_tilt_deg)
        ct, st = math.cos(tilt), math.sin(tilt)
        u = cfg.radius * s
        v = 0.5 * cfg.radius * s2
        u_dot = cfg.radius * w * c
        v_dot = cfg.radius * w * c2
        u_acc = -cfg.radius * w**2 * s
        v_acc = -2.0 * cfg.radius * w**2 * s2
        pos = torch.stack(
            [u, ct * v, cfg.altitude + st * v], dim=-1
        )
        vel = torch.stack([u_dot, ct * v_dot, st * v_dot], dim=-1)
        acc = torch.stack([u_acc, ct * v_acc, st * v_acc], dim=-1)

        # A dynamically feasible payload path requires the cable direction
        # n*=(x_p_ddot*+g*e3)/||x_p_ddot*+g*e3||. Reel against both payload
        # height and n_z* so x_q*=x_p*+l*n* stays at constant altitude.
        u_jerk = -cfg.radius * w**3 * c
        v_jerk = -4.0 * cfg.radius * w**3 * c2
        u_snap = cfg.radius * w**4 * s
        v_snap = 8.0 * cfg.radius * w**4 * s2
        jerk = torch.stack([u_jerk, ct * v_jerk, st * v_jerk], dim=-1)
        snap = torch.stack([u_snap, ct * v_snap, st * v_snap], dim=-1)
        gravity_up = acc.new_tensor([0.0, 0.0, cfg.gravity])
        required = acc + gravity_up
        required_norm = required.norm(dim=-1).clamp_min(1e-6)
        norm_rate = (required * jerk).sum(dim=-1) / required_norm
        norm_acc = (
            (jerk.square().sum(dim=-1) + (required * snap).sum(dim=-1))
            / required_norm
            - (required * jerk).sum(dim=-1).square() / required_norm.pow(3)
        )
        vertical = required[:, 2].clamp_min(1e-6)
        vertical_rate = jerk[:, 2]
        vertical_acc = snap[:, 2]
        direction_scale = required_norm / vertical  # 1 / n_z*
        direction_scale_rate = (
            norm_rate / vertical
            - required_norm * vertical_rate / vertical.square()
        )
        direction_scale_acc = (
            norm_acc / vertical
            - 2.0 * norm_rate * vertical_rate / vertical.square()
            - required_norm * vertical_acc / vertical.square()
            + 2.0 * required_norm * vertical_rate.square() / vertical.pow(3)
        )
        height_gap = cfg.length_nominal - st * v
        height_gap_rate = -st * v_dot
        height_gap_acc = -st * v_acc
        length = height_gap * direction_scale
        length_rate = (
            height_gap_rate * direction_scale
            + height_gap * direction_scale_rate
        )
        length_acc = (
            height_gap_acc * direction_scale
            + 2.0 * height_gap_rate * direction_scale_rate
            + height_gap * direction_scale_acc
        )
    else:
        raise ValueError(
            f"unknown trajectory '{cfg.trajectory}' "
            "(use 'circle' or 'tilted_figure8')"
        )
    if cfg.trajectory == "circle":
        # Reel once per lap, phase-shifted from the vertical motion.
        lp = phase + 0.5 * math.pi
        length = cfg.length_nominal + cfg.length_amplitude * torch.sin(lp)
        length_rate = cfg.length_amplitude * w * torch.cos(lp)
        length_acc = -cfg.length_amplitude * w**2 * torch.sin(lp)
    return Reference(pos, vel, acc, length, length_rate, length_acc)


def cable_direction(r: torch.Tensor) -> torch.Tensor:
    """Return ``n=[r, sqrt(1-r^T r)]`` on the upper cable chart."""
    nz = torch.sqrt((1.0 - r.square().sum(dim=-1)).clamp_min(1e-8))
    return torch.cat([r, nz[:, None]], dim=-1)


@dataclass
class CableTerms:
    """Geometry terms appearing in the full control-affine equations."""

    direction: torch.Tensor
    matrix_b: torch.Tensor
    b_dot_v: torch.Tensor
    transverse_drift: torch.Tensor
    length_drift: torch.Tensor


def cable_terms(
    r: torch.Tensor,
    r_dot: torch.Tensor,
    length: torch.Tensor,
    length_rate: torch.Tensor,
) -> CableTerms:
    """Evaluate ``n``, ``B``, ``B_dot*v``, and both uncontrolled drift terms."""
    n = cable_direction(r)
    batch = r.shape[0]
    b = r.new_zeros(batch, 3, 2)
    b[:, :2, :] = torch.eye(2, device=r.device, dtype=r.dtype)
    s = n[:, 2].clamp_min(1e-6)
    b[:, 2, :] = -r / s[:, None]
    r2 = r.square().sum(dim=-1)
    v2 = r_dot.square().sum(dim=-1)
    rv = (r * r_dot).sum(dim=-1)
    bottom = -((1.0 - r2) * v2 + rv.square()) / s.pow(3)
    b_dot_v = torch.stack(
        [torch.zeros_like(bottom), torch.zeros_like(bottom), bottom], dim=-1
    )
    btb = b.mT @ b
    projected = torch.linalg.solve(btb, (b.mT @ b_dot_v[:, :, None])).squeeze(-1)
    transverse_drift = -projected - (
        2.0 * length_rate / length.clamp_min(1e-6)
    )[:, None] * r_dot
    length_drift = -(n * (length[:, None] * b_dot_v)).sum(dim=-1)
    return CableTerms(n, b, b_dot_v, transverse_drift, length_drift)


def full_accelerations(
    r: torch.Tensor,
    r_dot: torch.Tensor,
    length: torch.Tensor,
    length_rate: torch.Tensor,
    lift_specific: torch.Tensor,
    tension_specific: torch.Tensor,
    cfg: ModelCfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, CableTerms]:
    """Evaluate the paper's full system without effective-control substitution.

    ``lift_specific=f_L/m_q`` and ``tension_specific=tau/m_p`` retain their
    physical nonzero hover equilibria.  Returned accelerations are
    ``(r_ddot, l_ddot, payload_acceleration, cable_terms)``.
    """
    terms = cable_terms(r, r_dot, length, length_rate)
    btb = terms.matrix_b.mT @ terms.matrix_b
    transverse_control = torch.linalg.solve(
        btb,
        terms.matrix_b.mT @ lift_specific[:, :, None],
    ).squeeze(-1) / length[:, None].clamp_min(1e-6)
    r_accel = terms.transverse_drift + transverse_control
    mass_ratio = (cfg.payload_mass + cfg.drone_mass) / cfg.drone_mass
    length_accel = (
        terms.length_drift
        + (terms.direction * lift_specific).sum(dim=-1)
        - mass_ratio * tension_specific
    )
    gravity = lift_specific.new_tensor([0.0, 0.0, -cfg.gravity])
    payload_accel = gravity + terms.direction * tension_specific[:, None]
    return r_accel, length_accel, payload_accel, terms


def filter_z_cbf(
    r: torch.Tensor,
    r_dot: torch.Tensor,
    z_nominal: torch.Tensor,
    cfg: ModelCfg,
    z_max: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project ``z`` into the magnitude ball and exponential-HOCBF half-space.

    Returns ``(z_safe, intervention_norm, infeasible)``.  The radial/tangential
    decomposition gives an analytical batched projection suitable for thousands of
    environments; no per-environment QP solver is involved.
    """
    eps = 1e-7
    limit = cfg.z_max if z_max is None else float(z_max)
    z_norm = z_nominal.norm(dim=-1, keepdim=True).clamp_min(eps)
    z = z_nominal * (limit / z_norm).clamp(max=1.0)
    rn = r.norm(dim=-1, keepdim=True)
    r_hat = r / rn.clamp_min(eps)
    t_hat = torch.stack([-r_hat[:, 1], r_hat[:, 0]], dim=-1)
    z_rad = (z * r_hat).sum(dim=-1)
    z_tan = (z * t_hat).sum(dim=-1).clamp(-limit, limit)
    radial_budget = torch.sqrt((limit**2 - z_tan.square()).clamp_min(0.0))

    h = cfg.cbf_radius**2 - r.square().sum(dim=-1)
    rv = (r * r_dot).sum(dim=-1)
    bound = (
        -r_dot.square().sum(dim=-1)
        - (cfg.cbf_k1 + cfg.cbf_k2) * rv
        + 0.5 * cfg.cbf_k1 * cfg.cbf_k2 * h
    )
    cbf_radial_max = bound / rn.squeeze(-1).clamp_min(eps)
    upper = torch.minimum(radial_budget, cbf_radial_max)
    lower = -radial_budget
    infeasible = upper < lower
    upper_feasible = torch.maximum(upper, lower)
    z_rad_safe = torch.minimum(torch.maximum(z_rad, lower), upper_feasible)
    safe = z_rad_safe[:, None] * r_hat + z_tan[:, None] * t_hat
    # At the chart origin there is no radial direction and the magnitude clip is all
    # that is needed; avoid choosing an arbitrary CBF normal there.
    safe = torch.where((rn < 1e-5).expand_as(safe), z, safe)
    intervention = (safe - z_nominal).norm(dim=-1)
    return safe, intervention, infeasible


class LengthPdL1:
    """Scalar length PD with a filtered matched-disturbance estimate.

    This is the minimal discrete L1-style structure needed for the first experiment:
    a fast bounded adaptation state estimates acceleration mismatch, while a slower
    low-pass state is the only estimate allowed into the control channel.
    """

    def __init__(self, num_envs: int, device: torch.device, cfg: ModelCfg):
        self.cfg = cfg
        self.d_hat = torch.zeros(num_envs, device=device)
        self.d_filtered = torch.zeros(num_envs, device=device)
        self.previous_rate = torch.zeros(num_envs, device=device)
        self.previous_command = torch.zeros(num_envs, device=device)

    def reset(self, env_ids: torch.Tensor, length_rate: torch.Tensor) -> None:
        """Reset estimator memory for newly initialized environments."""
        self.d_hat[env_ids] = 0.0
        self.d_filtered[env_ids] = 0.0
        self.previous_rate[env_ids] = length_rate
        self.previous_command[env_ids] = 0.0

    def command(
        self,
        length: torch.Tensor,
        length_rate: torch.Tensor,
        ref: Reference,
    ) -> torch.Tensor:
        """Update the L1 estimate and return bounded desired ``l_ddot``."""
        cfg = self.cfg
        measured_accel = (length_rate - self.previous_rate) / cfg.dt
        prediction_error = measured_accel - self.previous_command - self.d_hat
        self.d_hat += cfg.dt * cfg.l1_adaptation_rate * prediction_error
        self.d_hat.clamp_(-cfg.l1_disturbance_limit, cfg.l1_disturbance_limit)
        alpha = min(cfg.dt * cfg.l1_filter_bandwidth, 1.0)
        self.d_filtered += alpha * (self.d_hat - self.d_filtered)
        cmd = (
            ref.length_acceleration
            - cfg.length_kp * (length - ref.length)
            - cfg.length_kd * (length_rate - ref.length_rate)
            - self.d_filtered
        ).clamp(-cfg.length_accel_max, cfg.length_accel_max)
        self.previous_rate.copy_(length_rate)
        self.previous_command.copy_(cmd)
        return cmd
