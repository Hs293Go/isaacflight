"""VariableCableTrackTask for the PhysX X650 active-winch PPO environment."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import torch

from isaacflight import so3
from isaacflight.state import State
from isaacflight.task import Task


@dataclass
class VariableCableReference:
    """Payload and cable reference with exact time derivatives."""

    position: torch.Tensor
    velocity: torch.Tensor
    acceleration: torch.Tensor
    jerk: torch.Tensor
    length: torch.Tensor
    length_rate: torch.Tensor
    length_acceleration: torch.Tensor


@dataclass
class VariableCableTaskCfg:
    """Trajectory, safety, and reward parameters."""

    trajectory: str = "circle"
    radius: float = 1.0
    altitude: float = 1.5
    lap_s: float = 8.0
    figure8_tilt_deg: float = 25.0
    length_nominal: float = 1.0
    length_amplitude: float = 0.25
    minimum_length: float = 0.6
    maximum_length: float = 1.4
    hard_r: float = 0.70


def variable_cable_reference(
    phase: torch.Tensor, cfg: VariableCableTaskCfg
) -> VariableCableReference:
    """Evaluate the circle or level-drone tilted figure-eight reference."""
    w = 2.0 * math.pi / cfg.lap_s
    c, s = torch.cos(phase), torch.sin(phase)
    c2, s2 = torch.cos(2.0 * phase), torch.sin(2.0 * phase)
    if cfg.trajectory == "circle":
        pos = torch.stack(
            [
                cfg.radius * c,
                cfg.radius * s,
                torch.full_like(c, cfg.altitude),
            ],
            dim=-1,
        )
        vel = torch.stack(
            [-cfg.radius * w * s, cfg.radius * w * c, torch.zeros_like(c)],
            dim=-1,
        )
        acc = torch.stack(
            [
                -cfg.radius * w**2 * c,
                -cfg.radius * w**2 * s,
                torch.zeros_like(c),
            ],
            dim=-1,
        )
        jerk = torch.stack(
            [cfg.radius * w**3 * s, -cfg.radius * w**3 * c, torch.zeros_like(c)],
            dim=-1,
        )
        length = cfg.length_nominal + cfg.length_amplitude * c
        length_rate = -cfg.length_amplitude * w * s
        length_acc = -cfg.length_amplitude * w**2 * c
    elif cfg.trajectory == "tilted_figure8":
        tilt = math.radians(cfg.figure8_tilt_deg)
        ct, st = math.cos(tilt), math.sin(tilt)
        u, v = cfg.radius * s, 0.5 * cfg.radius * s2
        ud, vd = cfg.radius * w * c, cfg.radius * w * c2
        udd, vdd = -cfg.radius * w**2 * s, -2.0 * cfg.radius * w**2 * s2
        uj, vj = -cfg.radius * w**3 * c, -4.0 * cfg.radius * w**3 * c2
        us, vs = cfg.radius * w**4 * s, 8.0 * cfg.radius * w**4 * s2
        pos = torch.stack([u, ct * v, cfg.altitude + st * v], dim=-1)
        vel = torch.stack([ud, ct * vd, st * vd], dim=-1)
        acc = torch.stack([udd, ct * vdd, st * vdd], dim=-1)
        jerk = torch.stack([uj, ct * vj, st * vj], dim=-1)
        snap = torch.stack([us, ct * vs, st * vs], dim=-1)
        required = acc + acc.new_tensor([0.0, 0.0, 9.81])
        norm = required.norm(dim=-1).clamp_min(1e-6)
        norm_d = (required * jerk).sum(dim=-1) / norm
        dot = (required * jerk).sum(dim=-1)
        norm_dd = (
            (jerk.square().sum(dim=-1) + (required * snap).sum(dim=-1))
            / norm
            - dot.square() / norm.pow(3)
        )
        z = required[:, 2].clamp_min(1e-6)
        zd, zdd = jerk[:, 2], snap[:, 2]
        scale = norm / z
        scale_d = norm_d / z - norm * zd / z.square()
        scale_dd = (
            norm_dd / z
            - 2.0 * norm_d * zd / z.square()
            - norm * zdd / z.square()
            + 2.0 * norm * zd.square() / z.pow(3)
        )
        gap, gap_d, gap_dd = (
            cfg.length_nominal - st * v,
            -st * vd,
            -st * vdd,
        )
        length = gap * scale
        length_rate = gap_d * scale + gap * scale_d
        length_acc = gap_dd * scale + 2.0 * gap_d * scale_d + gap * scale_dd
    else:
        raise ValueError(f"unknown trajectory '{cfg.trajectory}'")
    return VariableCableReference(
        pos, vel, acc, jerk, length, length_rate, length_acc
    )


class VariableCableTrackTask(Task):
    """Track a payload path while respecting cable angle and length limits."""

    BASE_OBS_DIM = 37
    OBS_DIM = 41  # base observation plus four actual X650 rotor-speed states

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        dt: float = 0.008,
        cfg: VariableCableTaskCfg | None = None,
    ):
        self._n, self._dev, self._dt = num_envs, device, float(dt)
        self.cfg = cfg or VariableCableTaskCfg()
        self.phase = torch.zeros(num_envs, device=device)
        z = torch.zeros(num_envs, device=device)
        self._payload_err = z
        self._r_norm = z.clone()
        self._length_err = z.clone()
        self._drone_altitude_err = z.clone()
        self._done_ground = torch.zeros(num_envs, dtype=torch.bool, device=device)
        self._done_diverge = self._done_ground.clone()
        self._done_angle = self._done_ground.clone()
        self._done_length = self._done_ground.clone()
        self._done_length_low = self._done_ground.clone()
        self._done_length_high = self._done_ground.clone()

    def reference(self) -> VariableCableReference:
        """Current per-environment payload/cable reference."""
        return variable_cable_reference(self.phase, self.cfg)

    @staticmethod
    def _require(state: State) -> tuple[torch.Tensor, ...]:
        """Return active-rig state or fail loudly when the wrong rig was composed."""
        values = (
            state.payload_position,
            state.payload_velocity,
            state.cable_length,
            state.cable_velocity,
        )
        if any(v is None for v in values):
            raise ValueError("VariableCableTrackTask needs the active prismatic rig")
        return values  # type: ignore[return-value]

    @staticmethod
    def cable_state(
        state: State, payload_pos: torch.Tensor, payload_vel: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return normalized horizontal cable state ``(r, r_dot)``."""
        cable = state.position - payload_pos
        length = cable.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        direction = cable / length
        relative_velocity = state.linear_velocity - payload_vel
        length_rate = (direction * relative_velocity).sum(dim=-1, keepdim=True)
        direction_rate = (
            relative_velocity - direction * length_rate
        ) / length
        return direction[:, :2], direction_rate[:, :2]

    @staticmethod
    def drone_reference(
        ref: VariableCableReference,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return desired drone position and upward cable/thrust direction."""
        required = ref.acceleration + ref.acceleration.new_tensor([0.0, 0.0, 9.81])
        direction = required / required.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return ref.position + ref.length[:, None] * direction, direction

    def observation(self, state: State) -> torch.Tensor:
        """Payload/cable tracking state; the env appends four motor states."""
        p, pv, length, length_rate = self._require(state)
        ref = self.reference()
        r, r_dot = self.cable_state(state, p, pv)
        drone_position, direction = self.drone_reference(ref)
        direction_body = so3.quat_rotate(
            so3.quat_conjugate(state.attitude), direction
        )
        margin = (self.cfg.hard_r - r.norm(dim=-1))[:, None]
        obs = torch.cat(
            [
                ref.position - p,
                ref.velocity - pv,
                ref.velocity,
                ref.acceleration,
                r,
                r_dot,
                (ref.length - length)[:, None],
                (ref.length_rate - length_rate)[:, None],
                length[:, None],
                length_rate[:, None],
                drone_position - state.position,
                direction_body,
                state.linear_velocity,
                state.attitude,
                state.angular_velocity,
                margin,
            ],
            dim=-1,
        )
        if obs.shape[-1] != self.BASE_OBS_DIM:
            raise RuntimeError(
                f"base observation has width {obs.shape[-1]}, expected 37"
            )
        return obs

    def reward(self, state: State) -> torch.Tensor:
        """Positive-dominant tracking reward with cable safety regularization."""
        p, pv, length, _length_rate = self._require(state)
        ref = self.reference()
        err = (ref.position - p).norm(dim=-1)
        vel_err = (ref.velocity - pv).norm(dim=-1)
        r, _ = self.cable_state(state, p, pv)
        r_norm = r.norm(dim=-1)
        length_err = (ref.length - length).abs()
        drone_position, direction = self.drone_reference(ref)
        drone_err = (drone_position - state.position).norm(dim=-1)
        body_z = so3.quat_rotate(
            state.attitude,
            state.attitude.new_tensor([0.0, 0.0, 1.0]).expand_as(state.position),
        )
        tilt_err = 1.0 - (body_z * direction).sum(dim=-1).clamp(-1.0, 1.0)
        stop_margin = torch.minimum(
            length - self.cfg.minimum_length,
            self.cfg.maximum_length - length,
        )
        spin = state.angular_velocity.norm(dim=-1)
        return (
            0.5
            + 4.0 * torch.exp(-err / 0.4)
            + 4.0 * torch.exp(-err / 0.08)
            + 1.5 * torch.exp(-vel_err / 0.5)
            + 2.0 * torch.exp(-drone_err / 0.5)
            + 1.5 * torch.exp(-tilt_err / 0.15)
            - 0.8 * length_err
            - 3.0 * (torch.relu(0.05 - stop_margin) / 0.05).square()
            - 0.5 * r_norm.square()
            - 4.0 * (torch.relu(r_norm - 0.50) / 0.20).square()
            - 0.01 * spin.square()
        )

    def done(self, state: State) -> torch.Tensor:
        """Terminate on ground contact, divergence, or excessive cable angle."""
        p, _pv, length, _length_rate = self._require(state)
        ref = self.reference()
        r, _ = self.cable_state(state, p, _pv)
        self._done_ground = (state.position[:, 2] < 0.15) | (p[:, 2] < 0.05)
        self._done_diverge = (ref.position - p).norm(dim=-1) > 5.0
        self._done_angle = r.norm(dim=-1) >= self.cfg.hard_r
        self._done_length_low = length <= self.cfg.minimum_length + 0.005
        self._done_length_high = length >= self.cfg.maximum_length - 0.005
        self._done_length = self._done_length_low | self._done_length_high
        return (
            self._done_ground
            | self._done_diverge
            | self._done_angle
        )

    def post_step(self, state: State) -> None:
        """Advance the trajectory clock and cache evaluation metrics."""
        self.phase += self._dt * (2.0 * math.pi / self.cfg.lap_s)
        p, pv, length, _ = self._require(state)
        ref = self.reference()
        r, _ = self.cable_state(state, p, pv)
        self._payload_err = (ref.position - p).norm(dim=-1)
        self._r_norm = r.norm(dim=-1)
        self._length_err = (ref.length - length).abs()
        required = ref.acceleration + ref.acceleration.new_tensor([0.0, 0.0, 9.81])
        direction = required / required.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        desired_drone_z = ref.position[:, 2] + ref.length * direction[:, 2]
        self._drone_altitude_err = (state.position[:, 2] - desired_drone_z).abs()

    def metrics(self) -> dict[str, torch.Tensor]:
        """Per-env payload, cable, and drone-altitude metrics."""
        return {
            "payload_err": self._payload_err,
            "r_norm": self._r_norm,
            "length_err": self._length_err,
            "drone_altitude_err": self._drone_altitude_err,
            "done_ground": self._done_ground.float(),
            "done_diverge": self._done_diverge.float(),
            "done_angle": self._done_angle.float(),
            "done_length": self._done_length.float(),
            "done_length_low": self._done_length_low.float(),
            "done_length_high": self._done_length_high.float(),
        }

    def reset(self, env_ids: Any = None) -> None:
        """Randomize trajectory phase independently per resetting environment."""
        idx = slice(None) if env_ids is None else env_ids
        n = self.phase[idx].shape[0]
        self.phase[idx] = 2.0 * math.pi * torch.rand(n, device=self._dev)

    def initial_state(self, env_ids: Any) -> dict[str, torch.Tensor]:
        """Place the drone above the reference payload with a feasible cable tilt."""
        ref = variable_cable_reference(self.phase[env_ids], self.cfg)
        required = ref.acceleration + ref.acceleration.new_tensor([0.0, 0.0, 9.81])
        required_norm = required.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        direction = required / required_norm
        direction_rate = (
            ref.jerk - direction * (direction * ref.jerk).sum(dim=-1, keepdim=True)
        ) / required_norm
        position = ref.position + ref.length[:, None] * direction
        velocity = (
            ref.velocity
            + ref.length_rate[:, None] * direction
            + ref.length[:, None] * direction_rate
        )
        n = position.shape[0]
        # Shortest-arc body-z -> cable-force direction quaternion (xyzw). Starting
        # near the required tilt avoids teaching PPO to recover an artificial reset
        # transient at every randomized trajectory phase.
        attitude = torch.stack(
            [-direction[:, 1], direction[:, 0], torch.zeros(n, device=self._dev),
             1.0 + direction[:, 2]],
            dim=-1,
        )
        attitude /= attitude.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        omega_world = torch.linalg.cross(direction, direction_rate)
        angular_velocity = so3.quat_rotate(
            so3.quat_conjugate(attitude), omega_world
        )
        return {
            "position": position,
            "attitude": attitude,
            "linear_velocity": velocity,
            "angular_velocity": angular_velocity,
        }
