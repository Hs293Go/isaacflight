"""ActionDelay: the action-transport latency the vectorized env otherwise lacks.

The stock action path is `unity . ZOH` -- the policy's command reaches the plant the
same physics step, which no real loop achieves: scheduler phase, estimator/telemetry
transport, and an offboard round-trip (ROS 2 + DDS + PX4 offboard) stack to 5-20 ms.
This ring buffer delays each env's action by a per-env integer number of physics
steps, resampled per episode inside a `[lo, hi]` band, so a policy trains against the
latency jitter it will meet on hardware. A `[0, 0]` band is pass-through (off).

On reset an env's history zeroes, so its first `delay` steps replay the zero action --
mid-throttle per-rotor, exact hover + zero rates in CTBR mode: a benign hold, not a
transient kick.
"""

from __future__ import annotations

import torch


class ActionDelay:
    """Per-env k-step action delay over a shared ring buffer (leading batch dim N)."""

    def __init__(
        self,
        num_envs: int,
        action_dim: int,
        steps_lo: int,
        steps_hi: int,
        device: torch.device | str,
        generator: torch.Generator | None = None,
    ):
        """Allocate the ring for delays in `[steps_lo, steps_hi]` and sample them.

        Args:
            num_envs: env batch size.
            action_dim: action vector width.
            steps_lo: smallest per-env delay [physics steps] (>= 0).
            steps_hi: largest per-env delay [physics steps] (>= steps_lo).
            device: where the ring lives.
            generator: optional RNG for reproducible delay draws.
        """
        if not 0 <= steps_lo <= steps_hi:
            raise ValueError(f"need 0 <= lo <= hi, got [{steps_lo}, {steps_hi}]")
        self._lo, self._hi = int(steps_lo), int(steps_hi)
        self._dev = torch.device(device)
        self._gen = generator
        self._buf = torch.zeros(self._hi + 1, num_envs, action_dim, device=self._dev)
        self._delay = torch.full(
            (num_envs,), self._lo, dtype=torch.long, device=self._dev
        )
        self._rows = torch.arange(num_envs, device=self._dev)
        self._head = 0
        self.reset()

    @property
    def delays(self) -> torch.Tensor:
        """(num_envs,) current per-env delay [steps] (a privileged-obs candidate)."""
        return self._delay

    def step(self, actions: torch.Tensor) -> torch.Tensor:
        """Push this step's actions; return each env's delayed one (N, action_dim)."""
        size = self._buf.shape[0]
        self._head = (self._head + 1) % size
        self._buf[self._head] = actions
        slots = (self._head - self._delay) % size  # (N,) per-env read position
        return self._buf[slots, self._rows]

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Zero the envs' action history and resample their delay inside the band."""
        idx = slice(None) if env_ids is None else env_ids
        rows = self._rows.shape[0] if env_ids is None else len(env_ids)
        self._buf[:, idx] = 0.0
        self._delay[idx] = torch.randint(
            self._lo, self._hi + 1, (rows,), device=self._dev, generator=self._gen
        )
