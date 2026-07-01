"""Quadrotor: the multirotor airframe -- rotor geometry + a pluggable `Motor`.

ONE airframe for both the linear and classical plants: the only difference is the
`Motor` it owns (`InstantMotor` -> the linear curve; `LaggedMotor` -> first-order
motor lag + the OQCRL `i_rotor * dW` yaw reaction). `step` runs the motor, allocates the
per-rotor thrust to a body-FLU wrench (the `QuadrotorPlant` mixer: collective + arm
roll/pitch + kappa*thrust yaw), and folds the motor's reaction into the yaw when it
models one. The runner applies that wrench and PhysX integrates the rotation through the
real inertia + gyroscopic coupling -- we never kinematic-set the angular velocity.

Mass / inertia are the Articulation's (PhysX, single source of truth); `hover_thrust` /
`thrust_to_weight` DERIVE the hover point and TWR from a given mass.
"""

from __future__ import annotations

import torch

from isaacflight.motor import InstantMotor, LaggedMotor, Motor
from isaacflight.plant import QuadrotorPlant

# SourceOne 5-inch racer geometry (isaac-drone-racing CAD; betaflight motor layout).
_ARM_X, _ARM_Y = 0.1008, 0.0766  # m, forward / lateral motor offsets
_SOURCEONE_GEOM = {
    "rotor_x": (-_ARM_X, _ARM_X, -_ARM_X, _ARM_X),
    "rotor_y": (-_ARM_Y, -_ARM_Y, _ARM_Y, _ARM_Y),
    "yaw_signs": (-1.0, 1.0, 1.0, -1.0),
    "kappa": 0.0157,
}


class Quadrotor(QuadrotorPlant):
    """Multirotor airframe: geometry + allocation + a pluggable `Motor`."""

    def __init__(
        self,
        rotor_x: torch.Tensor | tuple[float, ...],
        rotor_y: torch.Tensor | tuple[float, ...],
        yaw_signs: torch.Tensor | tuple[float, ...],
        kappa: float,
        motor: Motor,
    ):
        """Define the rotor geometry and the motor model.

        Args:
            rotor_x: (n_rotors,) body-FLU x (forward) offset of each rotor [m].
            rotor_y: (n_rotors,) body-FLU y (left) offset of each rotor [m].
            yaw_signs: (n_rotors,) per-rotor yaw-reaction sign in FRD-z (+1 / -1).
            kappa: drag-to-thrust ratio cq/ct (steady yaw reaction per unit thrust).
            motor: the command->thrust model (`InstantMotor` linear, `LaggedMotor`
                classical) -- the only thing that differs between the two plants.
        """
        super().__init__(rotor_x, rotor_y, yaw_signs, kappa)
        self._motor = motor
        self._n_rotors = self._rx.shape[0]

    def step(
        self, action: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Command [-1,1] (..., n_rotors) -> body-FLU (force, torque); steps the motor.

        Runs the motor (lag + curve), allocates the thrust, and -- if the motor
        models a reaction -- adds `sum(yaw_sign * i_rotor * dW)` to the yaw, in
        the allocator's FRD->FLU sign. PhysX then integrates the rotation.
        """
        thrust, reaction = self._motor.step(action, dt)
        force, torque = self(thrust)  # allocation: tz = -sum(yaw_sign * kappa * thrust)
        if reaction is not None:
            yaw_react = (self._yaw * reaction).sum(dim=-1)
            torque = torch.stack(
                [torque[..., 0], torque[..., 1], torque[..., 2] - yaw_react], dim=-1
            )
        return force, torque

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset the motor state (a no-op for the stateless `InstantMotor`)."""
        self._motor.reset(env_ids)

    @property
    def motor_state(self) -> torch.Tensor | None:
        """The motor's per-rotor state for the obs (None for a stateless motor)."""
        return self._motor.state

    def to(self, device: torch.device | str) -> Quadrotor:
        """Move the geometry and the motor state to `device`; returns self."""
        super().to(device)
        self._motor.to(device)
        return self

    def hover_thrust(self, mass: torch.Tensor | float, gravity: float = 9.81):
        """Per-rotor thrust to hover at `mass` [N] (derived from the live mass)."""
        return mass * gravity / self._n_rotors

    def thrust_to_weight(self, mass: torch.Tensor | float, gravity: float = 9.81):
        """Max thrust-to-weight ratio for `mass` (n_rotors * max_thrust / m*g)."""
        return self._n_rotors * self._motor.max_thrust / (mass * gravity)

    @classmethod
    def sourceone_racer(cls, max_thrust: float = 4.6) -> Quadrotor:
        """SourceOne 5-inch racer with the linear (`InstantMotor`) plant, ~4:1 TWR."""
        return cls(**_SOURCEONE_GEOM, motor=InstantMotor(max_thrust))

    @classmethod
    def classical_racer(
        cls,
        num_envs: int,
        device: torch.device | str,
        *,
        max_thrust: float = 4.6,
        tau_inc: float = 0.03,
        tau_dec: float = 0.03,
    ) -> Quadrotor:
        """SourceOne racer with the classical (`LaggedMotor`: lag + dW reaction) plant.

        Defaults to symmetric `tau` (= the validated classical plant); pass `tau_inc <
        tau_dec` for the realistic asymmetric spin-up/down (isaaclab_contrib's idea).
        """
        motor = LaggedMotor(
            max_thrust, num_envs, 4, device, tau_inc=tau_inc, tau_dec=tau_dec
        )
        return cls(**_SOURCEONE_GEOM, motor=motor).to(device)
