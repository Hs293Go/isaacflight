"""Plant: per-rotor thrust -> body-FLU wrench. The control-allocation 'mixer'.

Pure geometry, torch-native, batch-aware. Given per-rotor thrust along body +z at the
arm positions, it sums the collective force and the r x F roll/pitch moments plus a
steady kappa-drag yaw reaction. The rotor *command -> thrust* motor model is left
OUT of scope (pluggable, a non-moat -- cf. apl20 / cybflight): pass thrust in Newtons.

This reproduces isaac-drone-racing's wrench allocation (RacerEnv._apply_action) exactly,
minus the pluggable motor-lag / body-drag / rotor-dW fidelity that lives in isaacrace.
It is the `Plant` an `ArticulationVehicle` takes: thrust (..., n_rotors) -> body-FLU
force/torque (..., 3).
"""

from __future__ import annotations

import torch


class QuadrotorPlant:
    """Static control allocation: per-rotor thrust [N] -> body-FLU (force, torque)."""

    def __init__(
        self,
        rotor_x: torch.Tensor | tuple[float, ...],
        rotor_y: torch.Tensor | tuple[float, ...],
        yaw_signs: torch.Tensor | tuple[float, ...],
        kappa: float,
    ):
        """Define the rotor geometry.

        Args:
            rotor_x: (n_rotors,) body-FLU x (forward) offset of each rotor [m].
            rotor_y: (n_rotors,) body-FLU y (left) offset of each rotor [m].
            yaw_signs: (n_rotors,) per-rotor yaw-reaction sign in FRD-z (+1 / -1).
            kappa: drag-to-thrust ratio cq/ct (yaw reaction per unit thrust).
        """
        self._rx = torch.as_tensor(rotor_x, dtype=torch.float32)
        self._ry = torch.as_tensor(rotor_y, dtype=torch.float32)
        self._yaw = torch.as_tensor(yaw_signs, dtype=torch.float32)
        self._kappa = float(kappa)
        # Forward mixer M: per-rotor thrust -> [Fz, tau_x, tau_y, tau_z] (body FLU);
        # `allocate` uses its pseudo-inverse (exact for a 4-rotor quad).
        mix = torch.stack([
            torch.ones_like(self._rx),
            self._ry,
            -self._rx,
            -self._yaw * self._kappa,
        ])
        self._mix_inv = torch.linalg.pinv(mix)  # (n_rotors, 4)

    def to(self, device: torch.device | str) -> QuadrotorPlant:
        """Move the geometry buffers to `device` (returns self for chaining)."""
        self._rx = self._rx.to(device)
        self._ry = self._ry.to(device)
        self._yaw = self._yaw.to(device)
        self._mix_inv = self._mix_inv.to(device)
        return self

    def __call__(self, thrust: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-rotor thrust (..., n_rotors) [N] -> body-FLU force/torque (..., 3)."""
        fz = thrust.sum(dim=-1)
        zeros = torch.zeros_like(fz)
        force = torch.stack([zeros, zeros, fz], dim=-1)
        tx = (self._ry * thrust).sum(dim=-1)  # sum_i r_y,i * T_i  (roll, FLU x)
        ty = -(self._rx * thrust).sum(dim=-1)  # -sum_i r_x,i * T_i (pitch, FLU y)
        tz = -(self._yaw * self._kappa * thrust).sum(dim=-1)  # FRD-z -> FLU-z flip
        torque = torch.stack([tx, ty, tz], dim=-1)
        return force, torque

    def allocate(self, thrust: torch.Tensor, torque: torch.Tensor) -> torch.Tensor:
        """Inverse mixer: (thrust [N], torque (...,3) [Nm]) -> per-rotor thrust (...,n).

        The companion of `__call__` a controller uses: given a body wrench, solve
        for the per-rotor thrusts (..., n_rotors), clamped non-negative. Exactly inverts
        `__call__` for a 4-rotor quad.
        """
        w = torch.cat([thrust[..., None], torque], dim=-1)  # (..., 4)
        return (w @ self._mix_inv.T).clamp(min=0.0)

    @classmethod
    def sourceone_racer(cls) -> QuadrotorPlant:
        """The 5-inch SourceOne racer geometry (isaac-drone-racing CAD).

        Arm offsets and kappa trace to isaacracelab.racer_env (SourceOne frame CAD,
        betaflight motor layout); the same numbers the validated IDR plant uses.
        """
        arm_x, arm_y = 0.1008, 0.0766  # m, forward / lateral motor offsets (CAD)
        return cls(
            rotor_x=(-arm_x, arm_x, -arm_x, arm_x),
            rotor_y=(-arm_y, -arm_y, arm_y, arm_y),
            yaw_signs=(-1.0, 1.0, 1.0, -1.0),
            kappa=0.0157,
        )
