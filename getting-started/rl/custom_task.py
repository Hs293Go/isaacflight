"""A Task you wrote yourself — the "train a policy to do SOMETHING" the pitch promises.

This lives in the DOWNSTREAM project, not in isaacflight. It subclasses the public
`Task` ABC and is hosted by `LabVectorizedEnv` through `cfg.task_factory` (see
`train_by_hand.py`) — the kernel runner never names or imports it. Note `OBS_DIM = 10`
(not the reference hover's 13, `tasks/hover.py`): the env sizes its observation
space from THIS number automatically, so a task and its obs width can't drift
apart.
"""

from __future__ import annotations

from typing import Any

import torch

from isaacflight import State, Task  # the public contract — nothing private imported


class SimpleHoverTask(Task):
    """Hold a target position: a minimal hover, defined entirely in consumer code."""

    OBS_DIM = 10  # rel_pos(3) + lin_vel(3) + attitude(4) -- deliberately NOT hover's 13

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        target: tuple[float, float, float] = (0.0, 0.0, 1.5),
    ):
        """Store the target; a real task would take its reward weights here too."""
        _ = num_envs
        self._target = torch.tensor(target, device=device)

    def observation(self, state: State) -> torch.Tensor:
        """Relative position to target + world velocity + attitude (10-vector)."""
        rel = self._target - state.position
        return torch.cat([rel, state.linear_velocity, state.attitude], dim=-1)

    def reward(self, state: State) -> torch.Tensor:
        """Positive-dominant hover reward -- the one rule that decides convergence.

        Do NOT use raw -distance. An all-negative reward + crash-termination makes DYING
        optimal (ending the episode stops the loss, and a terminated step bootstraps no
        future value) -> PPO learns to crash on spawn. The fix is a bounded POSITIVE
        proximity bonus (sharp near the target via tanh) + a per-step alive bonus, so
        sustained hover is the high-return strategy; a small speed penalty buys braking.
        """
        dist = torch.linalg.norm(self._target - state.position, dim=-1)
        speed = torch.linalg.norm(state.linear_velocity, dim=-1)
        proximity = 1.0 - torch.tanh(dist / 0.8)  # (0, 1], steep near the goal
        return 0.5 + 2.0 * proximity - 0.1 * speed  # alive + proximity - speed

    def done(self, state: State) -> torch.Tensor:
        """Terminate if grounded (z < 0.1 m) or more than 8 m from the target."""
        grounded = state.position[..., 2] < 0.1
        far = torch.linalg.norm(self._target - state.position, dim=-1) > 8.0
        return grounded | far

    def reset(self, env_ids: Any = None) -> None:
        """No task-internal episode state; the env writes the spawn pose."""
        _ = env_ids
