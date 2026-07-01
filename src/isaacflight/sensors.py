"""Sensor: turns the vehicle State into a measurement, gated by its own update rate.

Mirrors Pegasus's split between physics-rate sensors (IMU / GPS / barometer /
magnetometer) and render-rate graphical sensors (camera / lidar). The kernel lesson from
the stress test: the sensor compute must be BATCH-capable for the vectorized runner —
SITL needs one real IMU stream, batched RL needs N (or none, when the task uses
geometric observations). The update-at-rate pattern (each sensor decides whether enough
time has elapsed to emit) is preserved.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from isaacflight.state import State


class Sensor(ABC):
    """A sensor that outputs measurements at `update_rate` Hz (0 = every step)."""

    sensor_type: str
    update_rate: float = 0.0

    @abstractmethod
    def update(self, state: State, dt: float) -> Any | None:
        """Return a new (batched) measurement, or None if the rate has not elapsed."""

    def reset(self, env_ids: Any = None) -> None:
        """Reset internal accumulators for the given envs."""
        _ = env_ids  # unused by default
