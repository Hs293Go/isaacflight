"""Gymnasium environment for residual geometric control.

The nominal geometric controller remains responsible for stabilization,
wrench allocation, cable swing, and cable length.  The policy supplies a
bounded residual to the desired payload linear/angular acceleration.  The
plant uses episode-randomized payload mass and inertia while the controller
continues to use its nominal model.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable

import gymnasium as gym
import numpy as np
from gymnasium import spaces

try:
    from paper_sim import controller as baseline_controller
    from paper_sim import dynamics as nominal_dynamics
    from paper_sim import params as P
    from paper_sim.geometry import get_n, rotate_by_omega, skew, vee
    from paper_sim.trajectories import circle_trajectory, figure8_trajectory
except ImportError as exc:  # pragma: no cover - exercised by installation setup
    raise ImportError(
        "Cannot import paper_sim. Install automatica_simulation in the active "
        "environment (`pip install -e /path/to/automatica_simulation`) or add "
        "that repository to PYTHONPATH."
    ) from exc


TrajectoryFn = Callable[..., dict[str, np.ndarray]]


@dataclass(frozen=True)
class DomainSample:
    """Physical payload parameters held fixed for one episode."""

    mass_scale: float
    inertia_scale: np.ndarray
    mass: float
    inertia: np.ndarray


@dataclass(frozen=True)
class RewardWeights:
    position: float = 2.0
    velocity: float = 0.25
    attitude: float = 4.0
    angular_velocity: float = 0.15
    cable_direction: float = 0.20
    cable_length: float = 1.0
    action_linear: float = 0.05
    action_angular: float = 0.20
    action_rate_linear: float = 0.10
    action_rate_angular: float = 0.40


class ResidualGeometricEnv(gym.Env[np.ndarray, np.ndarray]):
    """Residual-PPO task with payload mass/inertia domain randomization.

    Action ``a in [-1, 1]^6`` is mapped to

    ``[delta_a_payload (m/s^2), delta_alpha_payload (rad/s^2)]``.

    The residual is inserted into the baseline controller's feedforward
    acceleration references.  Consequently ``action == 0`` executes the
    original geometric controller without modification.

    The linear (position) and angular (attitude) halves of the residual are
    scaled and penalized independently (``RewardWeights.action_linear`` vs.
    ``action_angular``, plus ``linear_residual_limit`` vs.
    ``angular_residual_limit``).  The lumped ``+/-10%`` overnight run
    (`train_out/geometric_residual_ppo_safe_50s_seed*`) found that a single
    shared scale/penalty lets the policy trade attitude for position: all
    three seeds failed with attitude error 158-660% worse than the geometric
    baseline despite a slight position win. Rotational excitation is weaker
    than translational excitation on this trajectory (the same asymmetry
    that made the paper_sim L1/UDE torque channel converge slower than the
    force channel), so an unweighted residual spends its capacity on
    position at attitude's expense unless corrected explicitly.
    """

    metadata = {"render_modes": []}

    def __init__(
        self,
        *,
        trajectory: str = "circle",
        episode_seconds: float = 20.0,
        control_dt: float = 0.02,
        physics_dt: float = 0.005,
        uncertainty: float = 0.10,
        linear_residual_limit: float = 2.0,
        angular_residual_limit: float = 2.0,
        initial_attitude_deg: float = 8.0,
        initial_angular_rate: float = 0.15,
        action_filter_tau: float = 0.10,
        reward_mode: str = "baseline_relative",
        randomize_phase: bool = True,
        reward_weights: RewardWeights | None = None,
    ) -> None:
        super().__init__()
        if uncertainty < 0.0 or uncertainty >= 1.0:
            raise ValueError("uncertainty must satisfy 0 <= uncertainty < 1")
        ratio = control_dt / physics_dt
        if not np.isclose(ratio, round(ratio)):
            raise ValueError("control_dt must be an integer multiple of physics_dt")
        if trajectory not in {"circle", "figure8", "mixed"}:
            raise ValueError("trajectory must be 'circle', 'figure8', or 'mixed'")
        if action_filter_tau < 0.0:
            raise ValueError("action_filter_tau must be nonnegative")
        if reward_mode not in {"absolute", "baseline_relative"}:
            raise ValueError("reward_mode must be 'absolute' or 'baseline_relative'")

        self.trajectory_name = trajectory
        self.episode_seconds = float(episode_seconds)
        self.control_dt = float(control_dt)
        self.physics_dt = float(physics_dt)
        self.physics_substeps = int(round(ratio))
        self.max_steps = int(round(episode_seconds / control_dt))
        self.uncertainty = float(uncertainty)
        self.action_scale = np.array(
            [linear_residual_limit] * 3 + [angular_residual_limit] * 3,
            dtype=np.float64,
        )
        self.initial_attitude_rad = float(np.deg2rad(initial_attitude_deg))
        self.initial_angular_rate = float(initial_angular_rate)
        self.action_filter_tau = float(action_filter_tau)
        self.reward_mode = reward_mode
        self.randomize_phase = bool(randomize_phase)
        self.weights = reward_weights or RewardWeights()

        self.action_space = spaces.Box(-1.0, 1.0, shape=(6,), dtype=np.float32)
        # 42 values; _observation documents their order and normalization.
        self.observation_space = spaces.Box(
            low=-20.0, high=20.0, shape=(42,), dtype=np.float32
        )

        self.state: dict[str, np.ndarray]
        self.controller_state: dict[str, Any]
        self.domain: DomainSample
        self.previous_action = np.zeros(6, dtype=np.float64)
        self.baseline_state: dict[str, np.ndarray] | None = None
        self.baseline_controller_state: dict[str, Any] | None = None
        self.trajectory_phase = 0.0
        self.trajectory_origin = np.zeros(3, dtype=np.float64)
        self.t = 0.0
        self.steps = 0
        self._trajectory_fn: TrajectoryFn = circle_trajectory
        self._last_info: dict[str, Any] | None = None

    def _sample_domain(self) -> DomainSample:
        low, high = 1.0 - self.uncertainty, 1.0 + self.uncertainty
        mass_scale = float(self.np_random.uniform(low, high))
        inertia_scale = self.np_random.uniform(low, high, size=3)
        inertia = P.J @ np.diag(inertia_scale)
        return DomainSample(
            mass_scale=mass_scale,
            inertia_scale=inertia_scale,
            mass=P.m_p * mass_scale,
            inertia=inertia,
        )

    def _select_trajectory(self) -> None:
        if self.trajectory_name == "mixed":
            self._trajectory_fn = (
                circle_trajectory if self.np_random.random() < 0.5 else figure8_trajectory
            )
        else:
            self._trajectory_fn = (
                circle_trajectory if self.trajectory_name == "circle" else figure8_trajectory
            )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.domain = self._sample_domain()
        self._select_trajectory()
        self.trajectory_phase = (
            float(self.np_random.uniform(0.0, 2.0 * np.pi / 0.3))
            if self.randomize_phase
            else 0.0
        )
        self.trajectory_origin = self._trajectory_fn(self.trajectory_phase)[
            "x_p_d"
        ].copy()
        axis = self.np_random.normal(size=3)
        axis /= max(float(np.linalg.norm(axis)), 1e-12)
        angle = float(
            self.np_random.uniform(-self.initial_attitude_rad, self.initial_attitude_rad)
        )
        R_IP0 = rotate_by_omega(np.eye(3), axis, angle)
        self.state = nominal_dynamics.initial_state(R_IP0=R_IP0)
        self.state["omega_p"] = self.np_random.uniform(
            -self.initial_angular_rate, self.initial_angular_rate, size=3
        )
        self.controller_state = baseline_controller.initial_controller_state()
        self.baseline_state = copy.deepcopy(self.state)
        self.baseline_controller_state = baseline_controller.initial_controller_state()
        self.previous_action = np.zeros(6, dtype=np.float64)
        self.t = 0.0
        self.steps = 0
        self._last_info = None
        traj = self._trajectory()
        return self._observation(traj), self._info()

    def _trajectory(self) -> dict[str, np.ndarray]:
        """Return the current reference, including the randomized phase."""
        traj = dict(self._trajectory_fn(self.t + self.trajectory_phase))
        traj["x_p_d"] = traj["x_p_d"].copy() - self.trajectory_origin
        return traj

    def _integrate(
        self, state: dict[str, np.ndarray], u: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Advance one control interval using the randomized payload plant."""
        for _ in range(self.physics_substeps):
            state = nominal_dynamics.rk4_step(
                state, u, self.physics_dt, self._randomized_deriv
            )
        return state

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        raw_action = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        if self.action_filter_tau > 0.0:
            alpha = np.exp(-self.control_dt / self.action_filter_tau)
            action = alpha * self.previous_action + (1.0 - alpha) * raw_action
        else:
            action = raw_action
        residual = action * self.action_scale

        nominal_traj = self._trajectory()
        traj = dict(nominal_traj)
        traj["a_p_d_ff"] = traj["a_p_d_ff"].copy() + residual[:3]
        traj["omegadot_p_d"] = traj["omegadot_p_d"].copy() + residual[3:]
        u, self.controller_state, control_info = baseline_controller.compute_control(
            self.state, traj, self.controller_state, self.control_dt
        )

        self.state = self._integrate(self.state, u)

        baseline_info = None
        if self.reward_mode == "baseline_relative":
            assert self.baseline_state is not None
            assert self.baseline_controller_state is not None
            baseline_u, self.baseline_controller_state, baseline_info = (
                baseline_controller.compute_control(
                    self.baseline_state,
                    nominal_traj,
                    self.baseline_controller_state,
                    self.control_dt,
                )
            )
            self.baseline_state = self._integrate(self.baseline_state, baseline_u)

        self.t += self.control_dt
        self.steps += 1
        nominal_traj = self._trajectory()

        terminated = self._unsafe()
        truncated = self.steps >= self.max_steps
        reward, costs = self._reward(control_info, baseline_info, action)
        if terminated:
            reward -= 100.0

        self.previous_action = action.copy()
        self._last_info = control_info
        info = self._info()
        info.update(costs)
        return self._observation(nominal_traj), float(reward), terminated, truncated, info

    def _randomized_deriv(
        self, state: dict[str, np.ndarray], u: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        """Zero-disturbance plant with randomized true payload parameters."""
        r = state["r"]
        R_IP = state["R_IP"]
        omega_p = state["omega_p"]
        true_J = self.domain.inertia
        true_J_inv = np.linalg.inv(true_J)
        R_PI = R_IP.T

        top = np.zeros((3, P.N))
        bottom = np.zeros((3, P.N))
        for j in range(P.N):
            n_j = get_n(r[j]).flatten()
            top[:, j] = (P.m_j[j] / self.domain.mass) * n_j
            true_Y_j = P.m_j[j] * true_J_inv
            bottom[:, j] = (
                true_Y_j @ skew(P.t_j[j].flatten()) @ R_PI @ n_j
            )
        applied_wrench = np.vstack([top, bottom]) @ u["tau"]
        gyro = true_J_inv @ (skew(omega_p) @ (true_J @ omega_p))

        return {
            "x_p": state["v_p"],
            "v_p": applied_wrench[:3] + P.g_I.flatten(),
            "R_IP": R_IP @ skew(omega_p),
            "omega_p": applied_wrench[3:] - gyro,
            "r": state["v"].copy(),
            "v": u["z_c"].copy(),
            "l": state["ldot"].copy(),
            "ldot": u["f_par_c"].copy(),
        }

    def _tracking_errors(
        self,
        traj: dict[str, np.ndarray],
        state: dict[str, np.ndarray] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
        state = self.state if state is None else state
        e_p = state["x_p"] - traj["x_p_d"]
        e_v = state["v_p"] - traj["v_p_d"]
        Rtilde = state["R_IP"].T @ traj["R_IP_d"]
        e_r = vee((Rtilde.T - Rtilde) / 2.0)
        e_omega = state["omega_p"] - Rtilde @ traj["omega_p_d"]
        psi = float(0.5 * np.trace(np.eye(3) - Rtilde))
        return e_p, e_v, e_r, e_omega, psi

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
                traj["v_p_d"] / 1.0,
                traj["a_p_d_ff"] / 1.0,
                self.previous_action,
            ]
        )
        return np.clip(obs, -20.0, 20.0).astype(np.float32)

    def _reward(
        self,
        control_info: dict[str, Any],
        baseline_info: dict[str, Any] | None,
        action: np.ndarray,
    ) -> tuple[float, dict[str, float]]:
        traj = self._trajectory()
        tracking_costs = self._tracking_costs(self.state, traj, control_info)
        action_delta = action - self.previous_action
        cost_action = self.weights.action_linear * float(
            action[:3] @ action[:3]
        ) + self.weights.action_angular * float(action[3:] @ action[3:])
        cost_action_rate = self.weights.action_rate_linear * float(
            action_delta[:3] @ action_delta[:3]
        ) + self.weights.action_rate_angular * float(action_delta[3:] @ action_delta[3:])
        costs = {
            **tracking_costs,
            "cost_action": cost_action,
            "cost_action_rate": cost_action_rate,
        }
        if self.reward_mode == "absolute":
            return 1.0 - sum(costs.values()), costs

        assert self.baseline_state is not None
        assert baseline_info is not None
        baseline_costs = self._tracking_costs(
            self.baseline_state, traj, baseline_info, prefix="baseline_"
        )
        tracking_improvement = sum(baseline_costs.values()) - sum(
            tracking_costs.values()
        )
        costs.update(baseline_costs)
        costs["tracking_improvement"] = tracking_improvement
        reward = tracking_improvement - costs["cost_action"] - costs["cost_action_rate"]
        return reward, costs

    def _tracking_costs(
        self,
        state: dict[str, np.ndarray],
        traj: dict[str, np.ndarray],
        control_info: dict[str, Any],
        prefix: str = "cost_",
    ) -> dict[str, float]:
        e_p, e_v, _, e_omega, psi = self._tracking_errors(traj, state)
        e_l = state["l"] - np.asarray(P.l0_j)
        zeta_r = np.asarray(control_info["zeta_r"])
        return {
            f"{prefix}position": self.weights.position * float(e_p @ e_p),
            f"{prefix}velocity": self.weights.velocity * float(e_v @ e_v),
            f"{prefix}attitude": self.weights.attitude * max(psi, 0.0),
            f"{prefix}angular_velocity": self.weights.angular_velocity
            * float(e_omega @ e_omega),
            f"{prefix}cable_direction": self.weights.cable_direction
            * float(np.sum(zeta_r**2)),
            f"{prefix}cable_length": self.weights.cable_length * float(e_l @ e_l),
        }

    def _unsafe(self) -> bool:
        arrays_finite = all(np.all(np.isfinite(value)) for value in self.state.values())
        if not arrays_finite:
            return True
        traj = self._trajectory()
        e_p, _, _, _, psi = self._tracking_errors(traj)
        max_cable_projection = float(np.max(np.linalg.norm(self.state["r"], axis=1)))
        return bool(
            np.linalg.norm(e_p) > 5.0
            or psi > 1.8
            or max_cable_projection > 0.95
            or np.any(self.state["l"] < 0.2)
            or np.any(self.state["l"] > 2.0)
        )

    def _info(self) -> dict[str, Any]:
        traj = self._trajectory()
        e_p, e_v, _, _, psi = self._tracking_errors(traj)
        return {
            "time": self.t,
            "position_error": float(np.linalg.norm(e_p)),
            "velocity_error": float(np.linalg.norm(e_v)),
            "attitude_error": psi,
            "cable_length_error": float(
                np.linalg.norm(self.state["l"] - np.asarray(P.l0_j))
            ),
            "mass_scale": self.domain.mass_scale,
            "inertia_scale": self.domain.inertia_scale.copy(),
            "trajectory_phase": self.trajectory_phase,
            "trajectory": "circle"
            if self._trajectory_fn is circle_trajectory
            else "figure8",
        }
