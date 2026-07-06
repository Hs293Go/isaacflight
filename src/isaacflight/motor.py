"""Motor: the pluggable per-rotor command->thrust model the airframe owns.

One seam, two implementations, so the `Quadrotor` airframe is a single class:
  - `InstantMotor` -- ideal: thrust tracks the command, no state, no reaction.
  - `LaggedMotor`  -- a real motor: first-order spin-up lag (asymmetric rise/fall time
    constants, as in isaaclab_contrib's Thruster) + the rotor angular acceleration that
    drives the OQCRL reaction torque `i_rotor * dW`.

`step` returns `(per-rotor thrust [N], yaw reaction [N*m] or None)`. The airframe
sums the thrust into the wrench and folds the reaction into the yaw (with the geometry
yaw-signs); PhysX integrates the rotation. A `None` reaction means "no motor-accel term"
(the instant case), so the airframe's wrench is genuinely one code path.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch


class Motor(ABC):
    """Base: per-rotor command [-1, 1] -> per-rotor thrust [N] (+ optional dW)."""

    def __init__(self, max_thrust: float):
        """Store the per-rotor thrust ceiling [N] (sets the airframe TWR)."""
        self.max_thrust = float(max_thrust)

    @property
    def state(self) -> torch.Tensor | None:
        """Per-rotor motor state for the obs ([-1, 1]); None for a stateless motor."""
        return None

    @abstractmethod
    def step(
        self, action: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Command (..., n) -> (per-rotor thrust [N], yaw reaction [N*m] | None)."""

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset any per-rotor state (no-op for a stateless motor)."""
        _ = env_ids

    def to(self, device: torch.device | str) -> Motor:
        """Move any state to `device` (no-op for a stateless motor); returns self."""
        return self


class InstantMotor(Motor):
    """Idealized motor: thrust = 0.5*(a+1)*max_thrust, no lag, no reaction (dW None)."""

    def step(self, action: torch.Tensor, dt: float) -> tuple[torch.Tensor, None]:
        """Linear curve: -1 -> 0, +1 -> max_thrust; the hover command is emergent."""
        return (0.5 * (action + 1.0) * self.max_thrust).clamp(min=0.0), None


class LaggedMotor(Motor):
    """Real motor: first-order spin-up lag + the OQCRL `i_rotor * dW` reaction torque.

    A throttle command spins each rotor toward its target with asymmetric time constants
    (`tau_inc` accelerating, `tau_dec` coasting down -- a real motor drives up
    faster than it spins down; the idea is borrowed from isaaclab_contrib's Thruster).
    `thrust = max_thrust * w**2` (quadratic curve -> hover at w=0.5, i.e. action 0).
    The rotor angular acceleration `dW` gives the reaction torque `i_rotor * dW`.
    Defaults are symmetric (`tau_inc == tau_dec`) -- the validated classical plant.
    """

    def __init__(
        self,
        max_thrust: float,
        num_envs: int,
        n_rotors: int,
        device: torch.device | str,
        *,
        tau_inc: float = 0.03,
        tau_dec: float = 0.03,
        w_max: float = 3000.0,
        i_rotor: float = 6.19e-6,
    ):
        """Build the motor state (w=0.5 ~ hover spin) and the lag/reaction params.

        Args:
            max_thrust: per-rotor thrust at full throttle [N].
            num_envs: batch size -- the motor state is (num_envs, n_rotors).
            n_rotors: rotors per vehicle.
            device: where the motor state lives.
            tau_inc: spin-up time constant [s] (a 5-inch racing motor ~0.02-0.04).
            tau_dec: spin-down time constant [s]; equal to tau_inc by default (= the
                validated symmetric plant).
            w_max: full-throttle rotor speed [rad/s] (~3000 for a 5-inch prop); scales
                the normalized dw into the physical reaction torque.
            i_rotor: rotor+prop polar inertia [kg*m^2] -- the dW reaction term.
        """
        super().__init__(max_thrust)
        self._w = torch.full((num_envs, n_rotors), 0.5, device=device)
        self._tau_inc = float(tau_inc)
        self._tau_dec = float(tau_dec)
        self._w_max = float(w_max)
        self._i_rotor = float(i_rotor)

    def step(
        self, action: torch.Tensor, dt: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Lag toward throttle, thrust = max_thrust*w**2, reaction = i_rotor*dW."""
        throttle = 0.5 * (action + 1.0)  # [-1, 1] -> [0, 1]
        tau = torch.where(throttle >= self._w, self._tau_inc, self._tau_dec)
        d_w = (throttle - self._w) / tau  # normalized rate
        self._w = torch.clamp(self._w + dt * d_w, 0.0, 1.0)
        thrust = self.max_thrust * self._w**2
        reaction = self._i_rotor * d_w * self._w_max  # i_rotor * dW [N*m], per rotor
        return thrust, reaction

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Reset the motor state to ~hover spin (w=0.5 at TWR 4) for `env_ids`."""
        idx = slice(None) if env_ids is None else env_ids
        self._w[idx] = 0.5

    def to(self, device: torch.device | str) -> LaggedMotor:
        """Move the motor state to `device`; returns self."""
        self._w = self._w.to(device)
        return self

    @property
    def state(self) -> torch.Tensor:
        """The lagged motor state, normalized to [-1, 1] for the obs (real motor_w)."""
        return 2.0 * self._w - 1.0
