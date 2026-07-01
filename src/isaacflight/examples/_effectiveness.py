"""EffectivenessQuadrotor: IDR's classical OQCRL plant as an IF airframe (path a).

Mirrors `isaacracelab.racer_env._apply_action`: the OQCRL effectiveness model (1st-order
motor lag -> per-rotor thrust + drag + yaw reaction) as a body-FLU wrench. Stateful
(`motor_w`): it gives IF the same dynamics `race_classical` trained on (closing the
path-(b) fidelity gap) and exposes the REAL lagged `motor_w` for IDR's 20-d obs (vs the
`~command` proxy). IF's sim is `decimation=1, dt=0.01` == IDR's OQCRL 100 Hz, so the lag
integrates identically.

Mass is read from the Articulation (per-env); body velocity is fed each step (drag).
Imports the IDR sibling dynamics (Isaac-free), sharing `_idr_task`'s sys.path shim.
"""

from __future__ import annotations

from pathlib import Path
import sys

import numpy as np
import torch

from isaacflight import conversions

_IDR_SRC = Path(__file__).resolve().parents[4] / "isaac-drone-racing/src"
if str(_IDR_SRC) not in sys.path:
    sys.path.insert(0, str(_IDR_SRC))

from isaacrace import dynamics as idyn_np  # noqa: E402  (PARAMS_5INCH)
from isaacracelab import dynamics_torch as idyn  # noqa: E402

# SourceOne geometry (racer_env constants): FLU rotor offsets + FRD yaw-reaction signs.
_ARM_X, _ARM_Y = 0.1008, 0.0766
_ROTOR_RX = (-_ARM_X, _ARM_X, -_ARM_X, _ARM_X)
_ROTOR_RY = (-_ARM_Y, -_ARM_Y, _ARM_Y, _ARM_Y)
_YAW_SIGN_FRD = (-1.0, 1.0, 1.0, -1.0)
_KAPPA = 0.0157  # cq/ct reaction-to-thrust ratio
_I_ROTOR = 6.19e-6  # rotor+prop polar inertia (kg*m^2), the dW yaw-reaction term


class EffectivenessQuadrotor:
    """IDR's classical plant: action + body velocity + mass -> body-FLU wrench."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        mass: torch.Tensor,
        dt_s: float = 0.01,
    ):
        """Build the OQCRL params/geometry on `device`; `mass` is per-env (..., n)."""
        dev = device
        self._params = torch.as_tensor(
            np.asarray(idyn_np.PARAMS_5INCH), dtype=torch.float32, device=dev
        )
        self._rx = torch.tensor(_ROTOR_RX, device=dev)
        self._ry = torch.tensor(_ROTOR_RY, device=dev)
        self._yaw_sign = torch.tensor(_YAW_SIGN_FRD, device=dev)
        self._motor_w = torch.zeros((num_envs, 4), device=dev)
        self._mass = mass
        self._dt = float(dt_s)

    @property
    def motor_state(self) -> torch.Tensor:
        """The real lagged per-rotor motor state (..., 4) -- IDR's obs motor_w."""
        return self._motor_w

    def wrench(
        self, action: torch.Tensor, vb_flu: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Action (n,4) + FLU vel (n,3) -> body-FLU (force, torque); steps motor_w."""
        u = action
        d_w, _ = idyn.motor_derivative(self._motor_w, u, self._params)
        self._motor_w = torch.clamp(self._motor_w + self._dt * d_w, -1.0, 1.0)
        thrust = self._mass.unsqueeze(-1) * idyn.rotor_thrusts(
            self._motor_w, self._params
        )
        vb_frd = conversions.vec_flu_frd(vb_flu)
        accel_frd, _ = idyn.body_force_torque_accel(
            self._motor_w, u, vb_frd, self._params
        )
        _, d_w_rps2 = idyn.motor_derivative(self._motor_w, u, self._params)
        yaw_frd = (self._yaw_sign * (_KAPPA * thrust + _I_ROTOR * d_w_rps2)).sum(dim=-1)
        force = torch.stack(
            [
                self._mass * accel_frd[..., 0],
                -self._mass * accel_frd[..., 1],
                thrust.sum(dim=-1),
            ],
            dim=-1,
        )
        torque = torch.stack(
            [
                (self._ry * thrust).sum(dim=-1),
                -(self._rx * thrust).sum(dim=-1),
                -yaw_frd,
            ],
            dim=-1,
        )
        return force, torque

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Zero the motor state for `env_ids` (a fresh spin-up on respawn)."""
        idx = slice(None) if env_ids is None else env_ids
        self._motor_w[idx] = 0.0
