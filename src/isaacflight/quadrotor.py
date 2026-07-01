"""Quadrotor: the multirotor airframe -- rotor geometry + a pluggable `Motor`.

ONE airframe for both plants; the only difference is the `Motor` it owns
(`InstantMotor` -> the linear curve; `LaggedMotor` -> first-order motor lag + the
OQCRL `i_rotor*dW` yaw reaction). `thrusts` runs the motor and returns per-rotor
thrust + the yaw couple; the vehicle applies each thrust as a force at the rotor
link (PhysX forms r x F roll/pitch) and the couple on the body -- force-at-links.

The airframe owns its geometry directly and is NOT a mixer: the rotor positions
are realized by the USD rotor links, and `thrusts` needs only yaw-signs + kappa.
Control allocation (a desired wrench -> per-rotor commands) lives in the wrench-based
controller (`PDController`), built from this geometry. Mass / inertia are the
Articulation's; `hover_thrust` / `thrust_to_weight` derive hover + TWR from a mass.
"""

from __future__ import annotations

import torch

from isaacflight.motor import InstantMotor, LaggedMotor, Motor

# SourceOne 5-inch racer geometry (isaac-drone-racing CAD; betaflight motor layout).
_ARM_X, _ARM_Y = 0.1008, 0.0766  # m, forward / lateral motor offsets
_SOURCEONE_GEOM = {
    "rotor_x": (-_ARM_X, _ARM_X, -_ARM_X, _ARM_X),
    "rotor_y": (-_ARM_Y, -_ARM_Y, _ARM_Y, _ARM_Y),
    "yaw_signs": (-1.0, 1.0, 1.0, -1.0),
    "kappa": 0.0157,
}


class Quadrotor:
    """Multirotor airframe: rotor geometry + a pluggable `Motor` (force-at-links)."""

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
            rotor_x: (n_rotors,) body-FLU x rotor offset [m]. The layout; the force is
                applied at the USD rotor links, not via this position.
            rotor_y: (n_rotors,) body-FLU y rotor offset [m].
            yaw_signs: (n_rotors,) per-rotor yaw-reaction sign in FRD-z (+1 / -1).
            kappa: drag-to-thrust ratio cq/ct (steady yaw reaction per unit thrust).
            motor: the command->thrust model (`InstantMotor` linear, `LaggedMotor`
                classical) -- the only thing that differs between the two plants.
        """
        self._rx = torch.as_tensor(rotor_x, dtype=torch.float32)
        self._ry = torch.as_tensor(rotor_y, dtype=torch.float32)
        self._yaw = torch.as_tensor(yaw_signs, dtype=torch.float32)
        self._kappa = float(kappa)
        self._motor = motor
        self._n_rotors = self._rx.shape[0]

    def thrusts(
        self, action: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Command [-1,1] (..., n) -> (per-rotor thrust [N], yaw couple [N*m]).

        The force-at-links primitive: the vehicle applies each thrust as +z at its
        rotor link (PhysX forms r x F roll/pitch), and the yaw couple
        `-Sum yaw_i*(kappa*T_i + i_rotor*dW_i)` as a body torque (no +z makes yaw).
        No manual mixing -- replicates IDR's `_apply_classical`.
        """
        thrust, reaction = self._motor.step(action, dt)
        react = reaction if reaction is not None else 0.0
        yaw = -(self._yaw * (self._kappa * thrust + react)).sum(dim=-1)  # FLU body-z
        return thrust, yaw

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset the motor state (a no-op for the stateless `InstantMotor`)."""
        self._motor.reset(env_ids)

    @property
    def motor_state(self) -> torch.Tensor | None:
        """The motor's per-rotor state for the obs (None for a stateless motor)."""
        return self._motor.state

    @property
    def rotor_offsets(self) -> tuple[torch.Tensor, torch.Tensor]:
        """The (rotor_x, rotor_y) positions [m] -- the canonical rotor order."""
        return self._rx, self._ry

    def to(self, device: torch.device | str) -> Quadrotor:
        """Move the geometry and the motor state to `device`; returns self."""
        self._rx = self._rx.to(device)
        self._ry = self._ry.to(device)
        self._yaw = self._yaw.to(device)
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
