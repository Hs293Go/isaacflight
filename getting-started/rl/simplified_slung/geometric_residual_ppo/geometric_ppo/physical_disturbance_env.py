"""Causal-UDE PPO gate with non-reduced UAV lift and attitude realization."""

from __future__ import annotations

from typing import Any

import numpy as np
from paper_sim import controller as baseline_controller, nonreduced_attitude as physical

from geometric_ppo.estimated_disturbance_env import EstimatedDisturbanceGatedEnv


class PhysicalDisturbanceGatedEnv(EstimatedDisturbanceGatedEnv):
    """Lower-fidelity gate between the control-affine and future PhysX plants.

    The policy interface, causal estimator, compensation limits, and geometric
    fallback are unchanged.  Only plant realization changes: auxiliary cable
    commands are converted to lift vectors and tracked through per-UAV SO(3)
    attitude dynamics before the cable state is reconstructed from geometry.
    """

    def __init__(self, **kwargs: Any) -> None:
        self.physical_state: dict[str, np.ndarray] | None = None
        self.baseline_physical_state: dict[str, np.ndarray] | None = None
        self.reference_states = physical.initial_reference_states()
        self.baseline_reference_states = physical.initial_reference_states()
        self._inner_info: dict[str, np.ndarray] | None = None
        self._baseline_inner_info: dict[str, np.ndarray] | None = None
        self._inner_failure: str | None = None
        self._baseline_inner_failure: str | None = None
        super().__init__(**kwargs)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        _, _ = super().reset(seed=seed, options=options)
        self.physical_state = physical.from_reduced(self.state)
        assert self.baseline_state is not None
        self.baseline_physical_state = physical.from_reduced(self.baseline_state)
        self.reference_states = physical.initial_reference_states()
        self.baseline_reference_states = physical.initial_reference_states()
        self._inner_info = None
        self._baseline_inner_info = None
        self._inner_failure = None
        self._baseline_inner_failure = None
        self.state = physical.reduced_view(self.physical_state)
        self.baseline_state = physical.reduced_view(self.baseline_physical_state)
        return self._observation(self._trajectory()), self._info()

    def _integrate(
        self, state: dict[str, np.ndarray], control: dict[str, np.ndarray]
    ) -> dict[str, np.ndarray]:
        if state is self.state:
            physical_state = self.physical_state
            reference_states = self.reference_states
            baseline = False
        elif state is self.baseline_state:
            physical_state = self.baseline_physical_state
            reference_states = self.baseline_reference_states
            baseline = True
        else:
            raise RuntimeError("physical integration received an unknown state")
        if physical_state is None:
            raise RuntimeError("reset() must initialize the physical plant")

        inner_info = {
            "lift_command": np.zeros((len(reference_states), 3)),
            "attitude_error": np.zeros(len(reference_states)),
        }
        for _ in range(self.physics_substeps):
            try:
                torque, reference_states, substep_info = physical.inner_control(
                    physical_state,
                    control,
                    reference_states,
                    self.physics_dt,
                )
            except FloatingPointError as error:
                if baseline:
                    self._baseline_inner_failure = str(error)
                else:
                    self._inner_failure = str(error)
                return physical.reduced_view(physical_state)
            lift_norm = np.linalg.norm(substep_info["lift_command"], axis=1)
            previous_lift_norm = np.linalg.norm(inner_info["lift_command"], axis=1)
            replace = lift_norm > previous_lift_norm
            inner_info["lift_command"][replace] = substep_info["lift_command"][replace]
            inner_info["attitude_error"] = np.maximum(
                inner_info["attitude_error"], substep_info["attitude_error"]
            )
            physical_state = physical.rk4_step(
                physical_state,
                control,
                torque,
                self.d_true_j,
                self.domain.mass,
                self.domain.inertia,
                self.physics_dt,
            )
        if baseline:
            self.baseline_physical_state = physical_state
            self.baseline_reference_states = reference_states
            self._baseline_inner_info = inner_info
        else:
            self.physical_state = physical_state
            self.reference_states = reference_states
            self._inner_info = inner_info
        return physical.reduced_view(physical_state)

    def _controller_command(
        self,
        state: dict[str, np.ndarray],
        trajectory: dict[str, np.ndarray],
        controller_state: dict[str, Any],
        gate: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any], dict[str, Any]]:
        payload_gate = float(np.mean(gate))
        disturbance = {
            "d_p": payload_gate * self.d_filtered_p,
            "d_r": payload_gate * self.d_filtered_r,
        }
        return baseline_controller.compute_control(
            state,
            trajectory,
            controller_state,
            self.control_dt,
            d_hat=disturbance,
        )

    def _unsafe(self) -> bool:
        if self._inner_failure is not None:
            return True
        if super()._unsafe():
            return True
        if self._inner_info is None:
            return False
        return bool(np.max(self._inner_info["attitude_error"]) > 1.8)

    def _info(self) -> dict[str, Any]:
        info = super()._info()
        if self._inner_info is not None:
            info.update(
                {
                    "uav_attitude_error_mean": float(
                        np.mean(self._inner_info["attitude_error"])
                    ),
                    "uav_attitude_error_max": float(
                        np.max(self._inner_info["attitude_error"])
                    ),
                    "lift_command_max": float(
                        np.max(np.linalg.norm(self._inner_info["lift_command"], axis=1))
                    ),
                }
            )
        info.update(
            {
                "inner_realization_failure": self._inner_failure is not None,
                "inner_realization_failure_reason": self._inner_failure,
            }
        )
        return info
