"""Reference tasks over the kernel `Task` contract. torch-native, batched.

A minimal `HoverTask` (hold a target ENU position) -- the smallest concrete Task that
exercises the whole composition (Vehicle read/apply, plant allocation, obs/reward/done).
IDR's `RaceCourse` is the racing instance; an aerial-manipulation reach/grasp task
comes next. Kept torch-only (no isaaclab) so it imports/unit-tests without a sim boot.
"""

from __future__ import annotations

from typing import Any

import torch

from isaacflight.state import State
from isaacflight.task import Task


class HoverTask(Task):
    """Hold a target ENU position; obs = relative pose + velocities + attitude."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        target: tuple[float, float, float] = (0.0, 0.0, 1.5),
        bound: float = 8.0,
        floor: float = 0.1,
    ):
        """Configure the hover target and the out-of-bounds box.

        Args:
            num_envs: env batch size.
            device: tensor device.
            target: ENU position to hold [m] (env-local).
            bound: terminate if more than `bound` m from target [m].
            floor: terminate if ENU z drops below `floor` m (ground hit).
        """
        self._n = num_envs
        self._target = torch.tensor(target, device=device)
        self._bound = bound
        self._floor = floor

    OBS_DIM = 13  # rel_pos(3) + lin_vel(3) + attitude(4) + ang_vel(3)

    def observation(self, state: State) -> torch.Tensor:
        """Relative position to target + world velocity + attitude + body rates."""
        rel = self._target - state.position
        return torch.cat(
            [rel, state.linear_velocity, state.attitude, state.angular_velocity], dim=-1
        )

    def reward(self, state: State) -> torch.Tensor:
        """Negative distance to target, with a light spin penalty for a stable hold."""
        dist = torch.linalg.norm(self._target - state.position, dim=-1)
        spin = torch.linalg.norm(state.angular_velocity, dim=-1)
        return -dist - 0.1 * spin

    def done(self, state: State) -> torch.Tensor:
        """Crashed if below the floor or outside the box around the target."""
        far = torch.linalg.norm(self._target - state.position, dim=-1) > self._bound
        grounded = state.position[..., 2] < self._floor
        return far | grounded

    def reset(self, env_ids: Any = None) -> None:
        """No task-internal episode state; the env writes the spawn pose."""
        _ = env_ids
