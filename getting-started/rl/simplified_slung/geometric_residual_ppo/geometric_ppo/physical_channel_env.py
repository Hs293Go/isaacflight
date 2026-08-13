"""Physical-realization PPO with separate transverse and parallel d_j gates."""

from __future__ import annotations

from typing import Any

from gymnasium import spaces
import numpy as np
from paper_sim import controller as baseline_controller, params as P
from paper_sim.geometry import get_n, get_Xi

from geometric_ppo.env import RewardWeights
from geometric_ppo.physical_disturbance_env import PhysicalDisturbanceGatedEnv


class PhysicalChannelGatedEnv(PhysicalDisturbanceGatedEnv):
    """Gate cable swing and cable-length disturbance channels independently.

    Actions ``[:N]`` gate ``Xi_j d_j`` in the transverse swing channel and
    actions ``[N:]`` gate ``n_j^T d_j`` in the parallel length channel.  This
    avoids forcing one confidence value onto effects that have opposite
    performance tradeoffs after physical lift/attitude realization.

    Payload ``d_p``/``d_r`` cancellation is intentionally disabled in this
    experiment because fixed-gate diagnostics did not improve the hard
    payload-uncertainty seeds.  Minimum action on all six channels remains the
    exact uncompensated geometric fallback.
    """

    def __init__(self, **kwargs: Any) -> None:
        kwargs.setdefault(
            "reward_weights",
            RewardWeights(attitude=8.0, cable_length=4.0),
        )
        kwargs.setdefault("gate_weight", 0.01)
        kwargs.setdefault("gate_rate_weight", 0.01)
        super().__init__(**kwargs)
        self.action_space = spaces.Box(
            -1.0, 1.0, shape=(2 * P.N,), dtype=np.float32
        )
        self.observation_space = spaces.Box(
            low=-20.0, high=20.0, shape=(52,), dtype=np.float32
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        _, _ = super().reset(seed=seed, options=options)
        self.previous_gate = np.zeros(2 * P.N, dtype=np.float64)
        self.previous_action = self.previous_gate.copy()
        return self._observation(self._trajectory()), self._info()

    def _compensate(
        self, control: dict[str, np.ndarray], gate: np.ndarray
    ) -> dict[str, np.ndarray]:
        compensated = {key: value.copy() for key, value in control.items()}
        transverse_gate = gate[: P.N]
        parallel_gate = gate[P.N :]
        for j in range(P.N):
            estimate = self.d_filtered_j[j]
            xi = get_Xi(self.state["r"][j], self.state["l"][j])
            direction = get_n(self.state["r"][j]).flatten()
            compensated["z_c"][j] -= transverse_gate[j] * (xi @ estimate)
            compensated["f_par_c"][j] -= parallel_gate[j] * (
                direction @ estimate
            )
        return compensated

    def _controller_command(
        self,
        state: dict[str, np.ndarray],
        trajectory: dict[str, np.ndarray],
        controller_state: dict[str, Any],
        gate: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
        del gate
        return baseline_controller.compute_control(
            state, trajectory, controller_state, self.control_dt
        )

    def _gate_from_action(
        self, normalized_action: np.ndarray, ramp: float
    ) -> np.ndarray:
        """Use a safe-centered opt-in gate: action ``<=0`` is fallback."""
        requested_gate = np.maximum(normalized_action, 0.0)
        return requested_gate * self.max_compensation_fraction * ramp
