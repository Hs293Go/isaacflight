"""Quadrotor: the multirotor airframe -- rotor geometry + a thrust curve.

The propulsion identity the runner and controller share: WHERE the rotors are (the
allocation, inherited from `QuadrotorPlant`) and HOW MUCH thrust each makes for a
normalized command (the thrust curve, with a REAL per-rotor max). It maps
action -> per-rotor thrust -> body wrench, and inverts wrench -> per-rotor thrust.

Mass / inertia are deliberately NOT owned here -- they belong to the Articulation (PhysX
is the single source of truth; a payload/arm changes them, the rotors' capability does
not). `hover_thrust` / `thrust_to_weight` DERIVE the hover point and TWR from a given
mass. The thrust curve is the pluggable, commodity slot: the default is a linear
command->thrust map with per-rotor `max_thrust`; IDR's effectiveness model
or Isaac Lab's contrib Thruster can replace it. This is the object whose ABSENCE forced
the old runner to invent a hover-relative affine with a guessed 2:1 ceiling.
"""

from __future__ import annotations

import torch

from isaacflight.plant import QuadrotorPlant


class Quadrotor(QuadrotorPlant):
    """Multirotor airframe: geometry + allocation + a thrust curve."""

    def __init__(
        self,
        rotor_x: torch.Tensor | tuple[float, ...],
        rotor_y: torch.Tensor | tuple[float, ...],
        yaw_signs: torch.Tensor | tuple[float, ...],
        kappa: float,
        max_thrust: float,
    ):
        """Define the rotor geometry and the thrust-curve ceiling.

        Args:
            rotor_x: (n_rotors,) body-FLU x (forward) offset of each rotor [m].
            rotor_y: (n_rotors,) body-FLU y (left) offset of each rotor [m].
            yaw_signs: (n_rotors,) per-rotor yaw-reaction sign in FRD-z (+1 / -1).
            kappa: drag-to-thrust ratio cq/ct (yaw reaction per unit thrust).
            max_thrust: per-rotor thrust at full command [N] -- the curve ceiling that
                sets the airframe's thrust-to-weight (no longer a guessed 2:1).
        """
        super().__init__(rotor_x, rotor_y, yaw_signs, kappa)
        self._max_thrust = float(max_thrust)
        self._n_rotors = self._rx.shape[0]

    def action_to_thrust(self, action: torch.Tensor) -> torch.Tensor:
        """Normalized per-rotor command [-1, 1] (..., n_rotors) -> per-rotor thrust [N].

        Linear curve: -1 -> 0, +1 -> max_thrust, so the hover command is wherever
        sum(thrust) == m*g -- an EMERGENT point on the curve, not a hardcoded centre.
        Swap this for a quadratic / motor-lag curve without touching the allocation.
        """
        return (0.5 * (action + 1.0) * self._max_thrust).clamp(min=0.0)

    def hover_thrust(self, mass: torch.Tensor | float, gravity: float = 9.81):
        """Per-rotor thrust to hover at `mass` [N] (derived from the live mass)."""
        return mass * gravity / self._n_rotors

    def thrust_to_weight(self, mass: torch.Tensor | float, gravity: float = 9.81):
        """Max thrust-to-weight ratio for `mass` (n_rotors * max_thrust / m*g)."""
        return self._n_rotors * self._max_thrust / (mass * gravity)

    @classmethod
    def sourceone_racer(cls, max_thrust: float = 4.6) -> Quadrotor:
        """SourceOne 5-inch racer: IDR geometry + a ~4:1-TWR thrust curve.

        max_thrust 4.6 N/rotor -> ~4:1 TWR at the racer's 0.472 kg (vs the old 2:1); a
        5-inch racing setup is realistically 4-8:1. Geometry/kappa trace to IDR's
        racer_env (SourceOne CAD). Configurable -- to be matched to IDR's effectiveness
        model for sim2sim.
        """
        arm_x, arm_y = 0.1008, 0.0766  # m, forward / lateral motor offsets (CAD)
        return cls(
            rotor_x=(-arm_x, arm_x, -arm_x, arm_x),
            rotor_y=(-arm_y, -arm_y, arm_y, arm_y),
            yaw_signs=(-1.0, 1.0, 1.0, -1.0),
            kappa=0.0157,
            max_thrust=max_thrust,
        )
