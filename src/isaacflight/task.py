"""Task: RL problem over a Vehicle — obs, reward, termination, reset. torch, batched.

Decoupled from the plant and the runner so one vehicle can host many tasks: racing
(course / gates / progress — IDR's `RaceCourse` is the reference instance), hovering, or
aerial manipulation (reach / grasp / hold). The kernel keeps the task plant-agnostic,
reading the `State` (+ task internals) and emitting batched obs/reward/done over envs.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import TYPE_CHECKING, Any, ClassVar

import torch

if TYPE_CHECKING:
    from isaacflight.state import State


class Task(ABC):
    """Defines obs / reward / termination / spawn for a `Vehicle` over an env batch.

    Concrete tasks MUST set the class attribute `OBS_DIM` — the width of the observation
    vector `observation()` returns. The runner reads it to size the env's observation
    space, so a task and its obs width can never drift out of sync.
    """

    OBS_DIM: ClassVar[int]

    def pre_step(self, state: State) -> None:
        """Snapshot pre-physics state for delta rewards (progress = pos_new - pos_old).

        Called once per step before physics; default no-op. IDR's racing reward
        needs the pre-step position, so the runner hands the `State` here to latch.
        """
        _ = state

    def post_step(self, state: State) -> None:
        """Advance per-step task state ONCE post-physics, before obs/reward/done.

        Default no-op. A stateful task (racing gate progress, manipulation phase)
        computes its transition here -- gate passed, target advanced, crashed -- and
        caches it, so the env's `done`/`reward`/`observation` calls are pure reads (the
        env calls `done` before `reward`, so neither may compute the shared transition).
        """
        _ = state

    def metrics(self) -> dict[str, torch.Tensor]:
        """Per-env scalar diagnostics to surface in the env `extras` (default none).

        Default empty. A task returns batched (num_envs,) tensors here (e.g. racing's
        `gates_passed`) so the runner can log them and `race_eval` can report
        them, without the env knowing the task's internals.
        """
        return {}

    def initial_state(self, env_ids: Any) -> dict[str, torch.Tensor] | None:
        """Task-defined spawn distribution for the resetting envs (default None).

        Default None -> the env uses its own spawn (e.g. hover's init-pose + noise box).
        A task that owns where the episode starts (racing: behind a random gate) returns
        a dict of env-local ENU-FLU tensors for `env_ids`: `position` (n, 3),
        `attitude` (n, 4) xyzw, `linear_velocity` (n, 3), `angular_velocity` (n, 3). The
        env adds its origins and converts the quat to Isaac wxyz at the boundary.
        """
        _ = env_ids
        return None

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


# The injection point for the runner: a callable `(num_envs, device) -> Task`. The
# runner is task-agnostic -- it hosts whatever this builds, so a downstream user plugs
# in their own Task without the kernel ever naming it.
TaskFactory = Callable[[int, "torch.device | str"], Task]
