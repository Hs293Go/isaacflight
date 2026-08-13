"""PPO-gated compensation driven by a causal delayed/noisy UDE estimate."""

from __future__ import annotations

from collections import deque
import copy
from typing import Any

import numpy as np
from paper_sim import params as P, ude_estimator
from paper_sim.dynamics_matrices import get_eta, get_mu

from geometric_ppo.disturbance_env import DisturbanceGatedGeometricEnv


class EstimatedDisturbanceGatedEnv(DisturbanceGatedGeometricEnv):
    """Measured-``d_j`` gate with a causal onboard-style UDE source.

    The estimator receives delayed state measurements with noise on payload
    velocity, payload angular rate, cable chart rate, and cable-length rate.
    Its raw estimate then passes through the same magnitude, rate, low-pass,
    ramp, and PPO-authority bounds as the validated direct-measurement task.
    """

    def __init__(
        self,
        *,
        ude_gain: float = 0.5,
        sensor_delay_seconds: float = 0.04,
        payload_velocity_noise_std: float = 0.01,
        angular_rate_noise_std: float = 0.005,
        cable_rate_noise_std: float = 0.005,
        length_rate_noise_std: float = 0.005,
        **kwargs: Any,
    ) -> None:
        if ude_gain <= 0.0:
            raise ValueError("ude_gain must be positive")
        if sensor_delay_seconds < 0.0:
            raise ValueError("sensor_delay_seconds must be nonnegative")
        noise_values = (
            payload_velocity_noise_std,
            angular_rate_noise_std,
            cable_rate_noise_std,
            length_rate_noise_std,
        )
        if any(value < 0.0 for value in noise_values):
            raise ValueError("sensor noise standard deviations must be nonnegative")

        self.ude_gain = float(ude_gain)
        self.sensor_delay_seconds = float(sensor_delay_seconds)
        self.payload_velocity_noise_std = float(payload_velocity_noise_std)
        self.angular_rate_noise_std = float(angular_rate_noise_std)
        self.cable_rate_noise_std = float(cable_rate_noise_std)
        self.length_rate_noise_std = float(length_rate_noise_std)
        self.estimator_state = ude_estimator.initial_state()
        self.d_ude_j = np.zeros((P.N, 3), dtype=np.float64)
        self.d_ude_p = np.zeros(3, dtype=np.float64)
        self.d_ude_r = np.zeros(3, dtype=np.float64)
        self.d_filtered_p = np.zeros(3, dtype=np.float64)
        self.d_filtered_r = np.zeros(3, dtype=np.float64)
        self._sensor_buffer: deque[dict[str, np.ndarray]] = deque()
        self._last_sensor_state: dict[str, np.ndarray] | None = None
        self._estimator_input_state: dict[str, np.ndarray] | None = None
        kwargs["measurement_noise_std"] = 0.0
        super().__init__(**kwargs)
        delay_steps = self.sensor_delay_seconds / self.control_dt
        if not np.isclose(delay_steps, round(delay_steps)):
            raise ValueError("sensor_delay_seconds must be a multiple of control_dt")
        self.sensor_delay_steps = int(round(delay_steps))

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        _, _ = super().reset(seed=seed, options=options)
        self.estimator_state = ude_estimator.initial_state()
        self.d_ude_j = np.zeros((P.N, 3), dtype=np.float64)
        self.d_ude_p = np.zeros(3, dtype=np.float64)
        self.d_ude_r = np.zeros(3, dtype=np.float64)
        self.d_filtered_p = np.zeros(3, dtype=np.float64)
        self.d_filtered_r = np.zeros(3, dtype=np.float64)
        initial_measurement = copy.deepcopy(self.state)
        self._last_sensor_state = initial_measurement
        initial_buffer = [
            copy.deepcopy(initial_measurement)
            for _ in range(self.sensor_delay_steps + 1)
        ]
        self._sensor_buffer = deque(
            initial_buffer,
            maxlen=self.sensor_delay_steps + 1,
        )
        self._estimator_input_state = copy.deepcopy(initial_measurement)
        self.measurement_valid = float(self.sensor_delay_steps == 0)
        return self._observation(self._trajectory()), self._info()

    def _noisy_sensor_state(self) -> dict[str, np.ndarray]:
        measured = copy.deepcopy(self.state)
        measured["v_p"] += self.np_random.normal(
            scale=self.payload_velocity_noise_std, size=3
        )
        measured["omega_p"] += self.np_random.normal(
            scale=self.angular_rate_noise_std, size=3
        )
        measured["v"] += self.np_random.normal(
            scale=self.cable_rate_noise_std, size=(P.N, 2)
        )
        measured["ldot"] += self.np_random.normal(
            scale=self.length_rate_noise_std, size=P.N
        )
        return measured

    def _update_disturbance_measurement(self) -> None:
        received = bool(self.np_random.random() >= self.measurement_dropout_probability)
        if received:
            sensor_state = self._noisy_sensor_state()
            self._last_sensor_state = sensor_state
        else:
            assert self._last_sensor_state is not None
            sensor_state = copy.deepcopy(self._last_sensor_state)
        self._sensor_buffer.append(sensor_state)
        self._estimator_input_state = copy.deepcopy(self._sensor_buffer[0])
        ready = self.steps >= self.sensor_delay_steps
        self.measurement_valid = float(received and ready)
        if not self.measurement_valid:
            return

        disturbance = ude_estimator.estimate(
            self._estimator_input_state, self.estimator_state, self.ude_gain
        )
        candidate = self._clip_estimate(disturbance["d_j"], axis=1)
        candidate_p = self._clip_estimate(disturbance["d_p"])
        candidate_r = self._clip_estimate(disturbance["d_r"])
        alpha = np.exp(-self.control_dt / self.disturbance_filter_tau)
        self.d_filtered_j = self._filter_estimate(
            self.d_filtered_j, candidate, alpha, axis=1
        )
        self.d_filtered_p = self._filter_estimate(self.d_filtered_p, candidate_p, alpha)
        self.d_filtered_r = self._filter_estimate(self.d_filtered_r, candidate_r, alpha)
        self.d_ude_j = candidate.copy()
        self.d_ude_p = candidate_p.copy()
        self.d_ude_r = candidate_r.copy()
        self.d_measured_j = candidate.copy()

    def _clip_estimate(
        self, estimate: np.ndarray, axis: int | None = None
    ) -> np.ndarray:
        """Clip an estimator block to the shared acceleration limit."""
        candidate = np.asarray(estimate, dtype=np.float64).copy()
        norm = np.linalg.norm(candidate, axis=axis, keepdims=axis is not None)
        candidate *= np.minimum(1.0, self.disturbance_limit / np.maximum(norm, 1e-12))
        return candidate

    def _filter_estimate(
        self,
        previous: np.ndarray,
        candidate: np.ndarray,
        alpha: float,
        axis: int | None = None,
    ) -> np.ndarray:
        """Apply the shared low-pass and Euclidean rate limit to one block."""
        delta = alpha * previous + (1.0 - alpha) * candidate - previous
        norm = np.linalg.norm(delta, axis=axis, keepdims=axis is not None)
        maximum_delta = self.disturbance_rate_limit * self.control_dt
        delta *= np.minimum(1.0, maximum_delta / np.maximum(norm, 1e-12))
        return previous + delta

    def _after_control(self, u: dict[str, np.ndarray]) -> None:
        if not self.measurement_valid:
            return
        assert self._estimator_input_state is not None
        measured = self._estimator_input_state
        mu = get_mu(
            measured["r"],
            measured["v"],
            measured["l"],
            measured["ldot"],
            measured["R_IP"],
            measured["omega_p"],
        )
        eta = get_eta(
            measured["r"],
            measured["v"],
            measured["l"],
            measured["R_IP"],
            measured["omega_p"],
        )
        self.estimator_state = ude_estimator.step(
            measured,
            u,
            mu,
            eta,
            self.ude_gain,
            self.control_dt,
            self.estimator_state,
        )

    def _info(self) -> dict[str, Any]:
        info = super()._info()
        info.update(
            {
                "d_ude_j": self.d_ude_j.copy(),
                "d_ude_p": self.d_ude_p.copy(),
                "d_ude_r": self.d_ude_r.copy(),
                "d_filtered_p": self.d_filtered_p.copy(),
                "d_filtered_r": self.d_filtered_r.copy(),
                "ude_estimation_error": float(
                    np.linalg.norm(self.d_ude_j - self.d_true_j)
                ),
                "sensor_delay_seconds": self.sensor_delay_seconds,
                "ude_gain": self.ude_gain,
            }
        )
        return info
