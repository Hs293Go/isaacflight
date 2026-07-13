"""HoverTask -- hold a position: the task-dir hover, trainable by NAME.

The ex-isaacflight reference hover, relocated downstream (the kernel never names
tasks). Because this file lives in the conventional `tasks/` directory, the packaged
trainer discovers it by bare name when run from the project root:

    uv run --group isaaclab isaacflight-train task=hover agent.max_iterations=200

The scan convention: a task module exposes `make(num_envs, device) -> Task` (here the
class itself, whose __init__ already has that signature). Public API only.
"""

from __future__ import annotations

from typing import Any

import torch

from isaacflight import State, Task


class HoverTask(Task):
    """Hold a target ENU position; obs = relative pose + velocities + attitude."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        target: tuple[float, float, float] = (0.0, 0.0, 1.5),
        bound: float = 8.0,
        floor: float = 0.1,
        alive: float = 0.5,
        pos_weight: float = 2.0,
        pos_scale: float = 0.8,
        vel_weight: float = 0.1,
        spin_weight: float = 0.05,
    ):
        """Configure the hover target, the out-of-bounds box, and the reward weights.

        Args:
            num_envs: env batch size.
            device: tensor device.
            target: ENU position to hold [m] (env-local).
            bound: terminate if more than `bound` m from target [m].
            floor: terminate if ENU z drops below `floor` m (ground hit).
            alive: per-step survival bonus (the anti-suicide term, see `reward`).
            pos_weight: weight on the bounded proximity bonus.
            pos_scale: tanh length scale of the proximity bonus [m] (smaller = sharper).
            vel_weight: weight on the linear-speed penalty.
            spin_weight: weight on the angular-speed penalty.
        """
        self._n = num_envs
        self._target = torch.tensor(target, device=device)
        self._bound = bound
        self._floor = floor
        self._alive = alive
        self._pos_weight = pos_weight
        self._pos_scale = pos_scale
        self._vel_weight = vel_weight
        self._spin_weight = spin_weight

    OBS_DIM = 13  # rel_pos(3) + lin_vel(3) + attitude(4) + ang_vel(3)

    def observation(self, state: State) -> torch.Tensor:
        """Relative position to target + world velocity + attitude + body rates."""
        rel = self._target - state.position
        return torch.cat(
            [rel, state.linear_velocity, state.attitude, state.angular_velocity], dim=-1
        )

    def reward(self, state: State) -> torch.Tensor:
        """Positive-dominant hover reward: alive + proximity bonus - velocity penalties.

        Deliberately NOT raw -distance. An all-negative reward plus episode
        termination makes *dying* optimal -- ending the episode stops the negative
        accumulation, and a terminated step does not bootstrap a future value. PPO
        duly learned to crash on spawn (mean episode length collapsed 227 -> ~52
        steps; "reward" rose only by dying sooner). The fix is the standard Isaac Lab
        quadcopter recipe: a bounded *positive* proximity bonus (steep near the target
        via tanh) plus a per-step alive bonus, so sustained hover at the target is the
        high-return strategy and a crash forfeits all that future reward. Light linear-
        and angular-speed penalties buy the anticipatory braking a tight hold needs
        (null position AND velocity together).
        """
        dist = torch.linalg.norm(self._target - state.position, dim=-1)
        speed = torch.linalg.norm(state.linear_velocity, dim=-1)
        spin = torch.linalg.norm(state.angular_velocity, dim=-1)
        proximity = 1.0 - torch.tanh(dist / self._pos_scale)  # (0,1], sharp near goal
        return (
            self._alive
            + self._pos_weight * proximity
            - self._vel_weight * speed
            - self._spin_weight * spin
        )

    def done(self, state: State) -> torch.Tensor:
        """Crashed if below the floor or outside the box around the target."""
        far = torch.linalg.norm(self._target - state.position, dim=-1) > self._bound
        grounded = state.position[..., 2] < self._floor
        return far | grounded

    def reset(self, env_ids: Any = None) -> None:
        """No task-internal episode state; the env writes the spawn pose."""
        _ = env_ids


make = HoverTask  # the task-dir convention: module exposes `make`
