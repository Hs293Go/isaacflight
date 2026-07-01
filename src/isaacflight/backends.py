"""Backend: a control source — given State (+ sensors), produce Actuation. Batch-native.

The unifying seam the backend stress test validated: a SITL autopilot (PX4 / ArduPilot
over MAVLink), an RL policy, and a manual/scripted controller are all `Backend`s. The
DATA contract holds across all three — state and sensor data in, `Actuation` out. Only
the EXECUTION model differs (lockstep single-env for SITL vs vectorized batched for RL),
and that split lives in the `Runner`, not here. The output is `Actuation` (rotors AND
joints), not Pegasus's rotor-only list.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaacflight.actuation import Actuation
    from isaacflight.state import State


class Backend(ABC):
    """Produces `Actuation` from `State` (+ sensor data). SITL, RL policy, or manual."""

    @abstractmethod
    def update_state(self, state: State) -> None:
        """Receive the latest batched vehicle `State`."""

    def update_sensor(self, sensor_type: str, data: Any) -> None:
        """Receive a sensor measurement.

        Override for autopilot/SITL backends that consume IMU, GPS, etc.; RL backends on
        geometric tasks can ignore it.
        """
        _ = sensor_type, data

    @abstractmethod
    def actuation(self) -> Actuation:
        """Return the `Actuation` to apply this step, generalizing `input_reference()`.

        For a lockstep SITL backend this may BLOCK on the autopilot round-trip (the hang
        the `LockstepRunner` quarantines); for an RL backend it is a non-blocking
        forward pass.
        """

    def reset(self, env_ids: Any = None) -> None:
        """Reset internal state for the given envs."""
        _ = env_ids
