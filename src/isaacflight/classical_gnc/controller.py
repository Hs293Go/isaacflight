"""Abstractions for classical control: setpoints, references, and controllers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Self

import torch

if TYPE_CHECKING:
    from isaacflight.actuation import Actuation
    from isaacflight.state import State


@dataclass
class QuadrotorControlSetpoint:
    """Tracking reference: position + feed-forward (vel / acc / body-rate) + yaw.

    Each vector is (3,) shared or (num_envs, 3) per-env; an unset feed-forward defaults
    to zero (hold semantics). `yaw` is the ENU heading setpoint [rad].
    """

    position: torch.Tensor
    velocity: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    acceleration: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    body_rate: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    yaw: float = 0.0


@dataclass
class InertialProperties:
    """Live, batch-aware rigid-body properties read from the articulation.

    Mass / inertia are the Articulation's (read live from the USD), never baked into
    the airframe spec -- so a slung-payload delta or a per-env inertia
    domain-randomization just changes these tensors. Batch shapes: `mass` () or (N,);
    `inertia` (3,) or (N, 3), principal [Ixx, Iyy, Izz] kg.m^2.
    """

    mass: torch.Tensor
    inertia: torch.Tensor

    def to(self, device: torch.device | str) -> InertialProperties:
        """Move mass / inertia to `device`; returns self."""
        self.mass = self.mass.to(device)
        self.inertia = self.inertia.to(device)
        return self


class QuadrotorController(ABC):
    """Abstract classical quadrotor controller: setpoint -> action."""

    @abstractmethod
    def to(self, device: torch.device | str) -> Self:
        """Move the controller's parameters to `device`; returns self."""

    @abstractmethod
    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset the controller's internal state (e.g. PID integrators)."""

    @abstractmethod
    def compute(
        self,
        state: State,
        setpoint: QuadrotorControlSetpoint,
        inertial: InertialProperties,
        allocation: torch.Tensor,
    ) -> Actuation:
        """Run one geometric control step; return the per-rotor-thrust `Actuation`.

        Args:
            state: current batched `State` (ENU world pos/vel, FLU attitude/body-rate).
            setpoint: the tracking reference + feed-forward terms.
            inertial: live mass / inertia (batch-aware); the gravity feed-forward and
                the angular-accel -> torque map.
            allocation: (n_rotors, 3) [Fz, tau_x, tau_y] -> per-rotor thrust map -- the
                pseudo-inverse of the airframe mixer (`Quadrotor.allocation`).
        """
