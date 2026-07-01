"""Task: RL problem over a Vehicle — obs, reward, termination, reset. torch, batched.

Decoupled from the plant and the runner so one vehicle can host many tasks: racing
(course / gates / progress — IDR's `RaceCourse` is the reference instance), hovering, or
aerial manipulation (reach / grasp / hold). The kernel keeps the task plant-agnostic,
reading the `State` (+ task internals) and emitting batched obs/reward/done over envs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from isaacflight.state import State


class Task(ABC):
    """Defines obs / reward / termination / spawn for a `Vehicle` over an env batch."""

    def pre_step(self, state: State) -> None:
        """Snapshot pre-physics state for delta rewards (progress = pos_new - pos_old).

        Called once per step before physics; default no-op. IDR's racing reward
        needs the pre-step position, so the runner hands the `State` here to latch.
        """
        _ = state

    @abstractmethod
    def observation(self, state: State) -> torch.Tensor:
        """Batched policy observation from the `State` (+ task internals)."""

    @abstractmethod
    def reward(self, state: State) -> torch.Tensor:
        """Batched reward."""

    @abstractmethod
    def done(self, state: State) -> torch.Tensor:
        """Batched termination flags (crashed / succeeded / timed out)."""

    @abstractmethod
    def reset(self, env_ids: Any = None) -> None:
        """Sample initial conditions for the given envs (the reset distribution)."""
