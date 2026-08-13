"""PPO-gated measured-disturbance compensation for geometric control.

The nominal geometric controller remains the complete tracking controller.
The policy only selects one nonnegative compensation gate per cable.  Action
``-1`` recovers the geometric controller exactly, action ``0`` selects half
the allowed compensation, and action ``1`` applies at most
``max_compensation_fraction`` of the filtered measured disturbance.

The disturbance channels follow ``Automatica2026Simulation/paper_sim_ude``:
``Xi_j @ d_j`` enters cable swing acceleration and ``n_j.T @ d_j`` enters
cable-length acceleration.  Compensation uses the negative of those terms.
"""

from __future__ import annotations

from typing import Any

from gymnasium import spaces
import numpy as np
from paper_sim import controller as baseline_controller, params as P
from paper_sim.geometry import get_n, get_Xi

from geometric_ppo.env import ResidualGeometricEnv


class DisturbanceGatedGeometricEnv(ResidualGeometricEnv):
    """Geometric controller with safely gated measured ``d_j`` compensation."""

    def __init__(
        self,
        *,
        disturbance_limit: float = 0.2,
        measurement_noise_std: float = 0.02,
        measurement_dropout_probability: float = 0.02,
        disturbance_filter_tau: float = 0.15,
        disturbance_rate_limit: float = 1.0,
        max_compensation_fraction: float = 0.5,
        compensation_ramp_seconds: float = 1.0,
        gate_weight: float = 0.001,
        gate_rate_weight: float = 0.002,
        **kwargs: Any,
    ) -> None:
        if disturbance_limit <= 0.0:
            raise ValueError("disturbance_limit must be positive")
        if measurement_noise_std < 0.0:
            raise ValueError("measurement_noise_std must be nonnegative")
        if not 0.0 <= measurement_dropout_probability < 1.0:
            raise ValueError("measurement_dropout_probability must be in [0, 1)")
        if disturbance_filter_tau <= 0.0:
            raise ValueError("disturbance_filter_tau must be positive")
        if disturbance_rate_limit <= 0.0:
            raise ValueError("disturbance_rate_limit must be positive")
        if not 0.0 <= max_compensation_fraction <= 1.0:
            raise ValueError("max_compensation_fraction must be in [0, 1]")
        if compensation_ramp_seconds < 0.0:
            raise ValueError("compensation_ramp_seconds must be nonnegative")

        self.disturbance_limit = float(disturbance_limit)
        self.measurement_noise_std = float(measurement_noise_std)
        self.measurement_dropout_probability = float(measurement_dropout_probability)
        self.disturbance_filter_tau = float(disturbance_filter_tau)
        self.disturbance_rate_limit = float(disturbance_rate_limit)
        self.max_compensation_fraction = float(max_compensation_fraction)
        self.compensation_ramp_seconds = float(compensation_ramp_seconds)
        self.gate_weight = float(gate_weight)
        self.gate_rate_weight = float(gate_rate_weight)
        self.d_true_j = np.zeros((P.N, 3), dtype=np.float64)
        self.d_measured_j = np.zeros((P.N, 3), dtype=np.float64)
        self.d_filtered_j = np.zeros((P.N, 3), dtype=np.float64)
        self.measurement_valid = 1.0
        self.previous_gate = np.zeros(P.N, dtype=np.float64)

        kwargs.pop("linear_residual_limit", None)
        kwargs.pop("angular_residual_limit", None)
        kwargs.pop("action_filter_tau", None)
        super().__init__(
            linear_residual_limit=0.0,
            angular_residual_limit=0.0,
            action_filter_tau=0.0,
            **kwargs,
        )
        self.action_space = spaces.Box(-1.0, 1.0, shape=(P.N,), dtype=np.float32)
        # 36 nominal tracking/reference values + 9 d_hat values + 3 previous
        # gates + one measurement-valid flag.
        self.observation_space = spaces.Box(
            low=-20.0, high=20.0, shape=(49,), dtype=np.float32
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        _, _ = super().reset(seed=seed, options=options)
        directions = self.np_random.normal(size=(P.N, 3))
        directions /= np.maximum(
            np.linalg.norm(directions, axis=1, keepdims=True), 1e-12
        )
        magnitudes = self.np_random.uniform(
            0.5 * self.disturbance_limit,
            self.disturbance_limit,
            size=(P.N, 1),
        )
        self.d_true_j = directions * magnitudes
        self.d_measured_j = np.zeros((P.N, 3), dtype=np.float64)
        self.d_filtered_j = np.zeros((P.N, 3), dtype=np.float64)
        self.measurement_valid = 1.0
        self.previous_gate = np.zeros(P.N, dtype=np.float64)
        self.previous_action = self.previous_gate.copy()
        traj = self._trajectory()
        return self._observation(traj), self._info()

    def _update_disturbance_measurement(self) -> None:
        self.measurement_valid = float(
            self.np_random.random() >= self.measurement_dropout_probability
        )
        if not self.measurement_valid:
            return

        measured = self.d_true_j + self.np_random.normal(
            scale=self.measurement_noise_std, size=(P.N, 3)
        )
        measured_norm = np.linalg.norm(measured, axis=1, keepdims=True)
        measured *= np.minimum(
            1.0, self.disturbance_limit / np.maximum(measured_norm, 1e-12)
        )
        alpha = np.exp(-self.control_dt / self.disturbance_filter_tau)
        target = alpha * self.d_filtered_j + (1.0 - alpha) * measured
        delta = target - self.d_filtered_j
        delta_norm = np.linalg.norm(delta, axis=1, keepdims=True)
        max_delta = self.disturbance_rate_limit * self.control_dt
        delta *= np.minimum(1.0, max_delta / np.maximum(delta_norm, 1e-12))
        self.d_measured_j = measured
        self.d_filtered_j += delta

    def _compensate(
        self, u: dict[str, np.ndarray], gate: np.ndarray
    ) -> dict[str, np.ndarray]:
        compensated = {key: value.copy() for key, value in u.items()}
        for j in range(P.N):
            d_hat = gate[j] * self.d_filtered_j[j]
            xi_j = get_Xi(self.state["r"][j], self.state["l"][j])
            compensated["z_c"][j] -= xi_j @ d_hat
            compensated["f_par_c"][j] -= get_n(self.state["r"][j]).flatten() @ d_hat
        return compensated

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        normalized_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self._update_disturbance_measurement()
        ramp = (
            1.0
            if self.compensation_ramp_seconds == 0.0
            else min(self.t / self.compensation_ramp_seconds, 1.0)
        )
        gate = self._gate_from_action(normalized_action, ramp)

        traj = self._trajectory()
        u, self.controller_state, control_info = self._controller_command(
            self.state, traj, self.controller_state, gate
        )
        u = self._compensate(u, gate)
        self._after_control(u)
        self.state = self._integrate(self.state, u)

        assert self.baseline_state is not None
        assert self.baseline_controller_state is not None
        baseline_u, self.baseline_controller_state, baseline_info = (
            self._controller_command(
                self.baseline_state,
                traj,
                self.baseline_controller_state,
                np.zeros(P.N),
            )
        )
        self.baseline_state = self._integrate(self.baseline_state, baseline_u)

        self.t += self.control_dt
        self.steps += 1
        traj = self._trajectory()
        terminated = self._unsafe()
        truncated = self.steps >= self.max_steps

        tracking_costs = self._tracking_costs(self.state, traj, control_info)
        baseline_costs = self._tracking_costs(
            self.baseline_state, traj, baseline_info, prefix="baseline_"
        )
        tracking_improvement = sum(baseline_costs.values()) - sum(
            tracking_costs.values()
        )
        gate_delta = gate - self.previous_gate
        cost_gate = self.gate_weight * float(gate @ gate)
        cost_gate_rate = self.gate_rate_weight * float(gate_delta @ gate_delta)
        reward = tracking_improvement - cost_gate - cost_gate_rate
        if terminated:
            reward -= 100.0

        self.previous_gate = gate.copy()
        self.previous_action = gate.copy()
        self._last_info = control_info
        info = self._info()
        info.update(tracking_costs)
        info.update(baseline_costs)
        info.update(
            {
                "tracking_improvement": tracking_improvement,
                "cost_gate": cost_gate,
                "cost_gate_rate": cost_gate_rate,
                "compensation_gate_mean": float(np.mean(gate)),
                "disturbance_estimation_error": float(
                    np.linalg.norm(self.d_filtered_j - self.d_true_j)
                ),
            }
        )
        return self._observation(traj), float(reward), terminated, truncated, info

    def _after_control(self, u: dict[str, np.ndarray]) -> None:
        """Update optional estimator memory after the applied control is known."""

    def _controller_command(
        self,
        state: dict[str, np.ndarray],
        trajectory: dict[str, np.ndarray],
        controller_state: dict[str, Any],
        gate: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
        """Compute nominal control; subclasses may add bounded estimates."""
        del gate
        return baseline_controller.compute_control(
            state, trajectory, controller_state, self.control_dt
        )

    def _gate_from_action(
        self, normalized_action: np.ndarray, ramp: float
    ) -> np.ndarray:
        """Map legacy actions so ``-1`` is fallback and ``+1`` is the cap."""
        requested_gate = 0.5 * (normalized_action + 1.0)
        return requested_gate * self.max_compensation_fraction * ramp

    def _randomized_deriv(
        self, state: dict[str, np.ndarray], u: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        deriv = super()._randomized_deriv(state, u)
        for j in range(P.N):
            deriv["v"][j] += get_Xi(state["r"][j], state["l"][j]) @ self.d_true_j[j]
            deriv["ldot"][j] += get_n(state["r"][j]).flatten() @ self.d_true_j[j]
        return deriv

    def _observation(self, traj: dict[str, np.ndarray]) -> np.ndarray:
        e_p, e_v, e_r, e_omega, _ = self._tracking_errors(traj)
        obs = np.concatenate(
            [
                e_p / 2.0,
                e_v / 2.0,
                e_r,
                e_omega / 2.0,
                self.state["r"].reshape(-1) / 0.5,
                self.state["v"].reshape(-1) / 2.0,
                (self.state["l"] - np.asarray(P.l0_j)) / 0.25,
                self.state["ldot"],
                traj["v_p_d"],
                traj["a_p_d_ff"],
                self.d_filtered_j.reshape(-1) / self.disturbance_limit,
                self.previous_gate,
                np.array([self.measurement_valid]),
            ]
        )
        return np.clip(obs, -20.0, 20.0).astype(np.float32)

    def _info(self) -> dict[str, Any]:
        info = super()._info()
        info.update(
            {
                "d_true_j": self.d_true_j.copy(),
                "d_measured_j": self.d_measured_j.copy(),
                "d_filtered_j": self.d_filtered_j.copy(),
                "measurement_valid": self.measurement_valid,
            }
        )
        return info
