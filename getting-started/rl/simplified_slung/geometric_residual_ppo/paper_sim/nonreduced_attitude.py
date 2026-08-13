"""Non-reduced multi-UAV plant with physical lift and attitude realization.

This staged analytical plant is confined to the research prototype.  It
reconnects the outer controller's auxiliary cable commands to per-UAV lift
vectors, then realizes their directions with a geometric SO(3) attitude loop.
It is ported from the validated sibling implementations
``Automatica2026Simulation/paper_sim_nonreduced`` and
``paper_sim_nonreduced_attitude``.

The module exists as a fidelity gate before an Isaac/PhysX implementation.  It
must not be moved into the shipped isaacflight kernel or used as ground-truth
dynamics by a production example.
"""

from __future__ import annotations

import numpy as np

from . import dynamics_matrices as DM, params as P
from .geometry import get_B, get_n, project_to_SO3, skew, vee

MIN_THRUST_DIRECTION_Z = 0.3
REFERENCE_FILTER_TAU = 0.08
ATTITUDE_GAINS = {
    # The sibling's 3/10 nominal gains are stable on its exact-orbit start but
    # leave the thrust cone under this task's attitude/rate and d_j resets.
    # A local physical-realization sweep found 5/20 to be the least aggressive
    # tested pair that survived both excitations for 10 s; 8/30 increased cable
    # error and peak lift.  See geometric_residual_ppo/PROGRESS.md.
    "b_omega": 5.0,
    "b_r": 20.0,
    "delta_R": 0.0,
    "epsilon_R": 0.05,
    "c2": 1.0,
}


def compute_cable_state(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Derive cable chart state from payload and per-UAV Cartesian state."""
    x_p = state["x_p"]
    v_p = state["v_p"]
    rotation = state["R_IP"]
    omega = state["omega_p"]
    omega_cross = skew(omega)
    r = np.zeros((P.N, 2))
    v = np.zeros((P.N, 2))
    length = np.zeros(P.N)
    length_rate = np.zeros(P.N)
    direction = np.zeros((P.N, 3))
    for j in range(P.N):
        offset = P.t_j[j].flatten()
        cable = state["x_j"][j] - x_p - rotation @ offset
        cable_length = float(np.linalg.norm(cable))
        cable_direction = cable / max(cable_length, 1e-12)
        cable_velocity = (
            state["v_j"][j] - v_p + rotation @ omega_cross @ offset
        )
        rate = float(cable_direction @ cable_velocity)
        direction_rate = (
            cable_velocity - cable_direction * rate
        ) / max(cable_length, 1e-12)
        r[j] = cable_direction[:2]
        v[j] = direction_rate[:2]
        length[j] = cable_length
        length_rate[j] = rate
        direction[j] = cable_direction
    return {
        "r": r,
        "v": v,
        "l": length,
        "ldot": length_rate,
        "n": direction,
    }


def reduced_view(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the control-affine state reconstructed from physical geometry."""
    cable = compute_cable_state(state)
    return {
        "x_p": state["x_p"],
        "v_p": state["v_p"],
        "R_IP": state["R_IP"],
        "omega_p": state["omega_p"],
        "r": cable["r"],
        "v": cable["v"],
        "l": cable["l"],
        "ldot": cable["ldot"],
    }


def from_reduced(state: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Construct a geometry-consistent physical state from a reduced state."""
    rotation = state["R_IP"].copy()
    omega_cross = skew(state["omega_p"])
    x_j = np.zeros((P.N, 3))
    v_j = np.zeros((P.N, 3))
    for j in range(P.N):
        direction = get_n(state["r"][j]).flatten()
        offset = P.t_j[j].flatten()
        x_j[j] = (
            state["x_p"]
            + rotation @ offset
            + state["l"][j] * direction
        )
        cable_velocity = (
            state["ldot"][j] * direction
            + state["l"][j] * get_B(state["r"][j]) @ state["v"][j]
        )
        v_j[j] = (
            state["v_p"] - rotation @ omega_cross @ offset + cable_velocity
        )
    return {
        "x_p": state["x_p"].copy(),
        "v_p": state["v_p"].copy(),
        "R_IP": rotation,
        "omega_p": state["omega_p"].copy(),
        "x_j": x_j,
        "v_j": v_j,
        "R_j": np.repeat(np.eye(3)[None, :, :], P.N, axis=0),
        "omega_j": np.zeros((P.N, 3)),
    }


def recover_lift(
    state: dict[str, np.ndarray],
    control: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray]:
    """Recover physical per-UAV lift and cable tension from auxiliary inputs."""
    cable = compute_cable_state(state)
    r = cable["r"]
    v = cable["v"]
    length = cable["l"]
    length_rate = cable["ldot"]
    rotation = state["R_IP"]
    omega = state["omega_p"]
    tension = control["tau"]

    z_physical = (
        control["z_c"].reshape(-1)
        - DM.get_Av(r, length, rotation) @ tension
        - DM.get_mu(r, v, length, length_rate, rotation, omega)
    ).reshape(P.N, 2)
    parallel = (
        control["f_par_c"]
        - DM.get_Al(r, rotation) @ tension
        - DM.get_eta(r, v, length, rotation, omega)
    )
    lift = np.zeros((P.N, 3))
    for j in range(P.N):
        lift[j] = P.m_j[j] * (
            length[j] * get_B(r[j]) @ z_physical[j]
            + cable["n"][j] * parallel[j]
        )
    return lift, tension * np.asarray(P.m_j)


def initial_reference_state() -> dict[str, np.ndarray | bool]:
    """Return dirty-derivative memory for one UAV attitude reference."""
    return {
        "R_d_prev": np.eye(3),
        "dotR_d_prev": np.zeros((3, 3)),
        "omega_d_prev": np.zeros(3),
        "dot_omega_d_prev": np.zeros(3),
        "initialized": False,
    }


def initial_reference_states() -> list[dict[str, np.ndarray | bool]]:
    """Return independent attitude-reference memory for every UAV."""
    return [initial_reference_state() for _ in range(P.N)]


def desired_attitude(direction: np.ndarray, yaw: float = 0.0) -> np.ndarray:
    """Construct a zero-yaw attitude whose body +Z follows ``direction``."""
    n_z = np.asarray(direction, dtype=float)
    n_z /= max(float(np.linalg.norm(n_z)), 1e-12)
    if n_z[2] < MIN_THRUST_DIRECTION_Z:
        raise FloatingPointError(
            f"commanded thrust direction z={n_z[2]:.3f} is outside the safe cone"
        )
    heading = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    n_y = np.cross(n_z, heading)
    n_y /= max(float(np.linalg.norm(n_y)), 1e-12)
    n_x = np.cross(n_y, n_z)
    return np.column_stack([n_x, n_y, n_z])


def _dirty_derivative(
    value: np.ndarray,
    previous: np.ndarray,
    derivative_previous: np.ndarray,
    dt: float,
) -> np.ndarray:
    beta = (2.0 * REFERENCE_FILTER_TAU - dt) / (
        2.0 * REFERENCE_FILTER_TAU + dt
    )
    return beta * derivative_previous + (1.0 - beta) * (
        value - previous
    ) / dt


def filter_reference(
    rotation_desired: np.ndarray,
    dt: float,
    state: dict[str, np.ndarray | bool],
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray | bool]]:
    """Filter online attitude derivatives required by the SO(3) tracker."""
    if not bool(state["initialized"]):
        state = dict(state)
        state["R_d_prev"] = rotation_desired.copy()
        state["initialized"] = True
    dot_rotation = _dirty_derivative(
        rotation_desired,
        np.asarray(state["R_d_prev"]),
        np.asarray(state["dotR_d_prev"]),
        dt,
    )
    omega_desired = vee(rotation_desired.T @ dot_rotation)
    dot_omega_desired = _dirty_derivative(
        omega_desired,
        np.asarray(state["omega_d_prev"]),
        np.asarray(state["dot_omega_d_prev"]),
        dt,
    )
    reference = {
        "R_d": rotation_desired,
        "omega_d": omega_desired,
        "dot_omega_d": dot_omega_desired,
    }
    next_state: dict[str, np.ndarray | bool] = {
        "R_d_prev": rotation_desired,
        "dotR_d_prev": dot_rotation,
        "omega_d_prev": omega_desired,
        "dot_omega_d_prev": dot_omega_desired,
        "initialized": True,
    }
    return reference, next_state


def attitude_torque(
    rotation: np.ndarray,
    omega: np.ndarray,
    reference: dict[str, np.ndarray],
) -> tuple[np.ndarray, float]:
    """Return the AGAS geometric attitude torque and configuration error."""
    rotation_error = reference["R_d"].T @ rotation
    basis = np.eye(3)
    e_r = sum(
        skew(basis[:, i]) @ rotation_error @ basis[:, i] for i in range(3)
    )
    omega_error = omega - rotation_error.T @ reference["omega_d"]
    e_a = omega_error + ATTITUDE_GAINS["c2"] * (P.J_q_inv @ e_r)
    e_a_norm = float(np.linalg.norm(e_a))
    delta = ATTITUDE_GAINS["delta_R"]
    robust = -(delta**2) * e_a / (
        delta * e_a_norm + ATTITUDE_GAINS["epsilon_R"]
    )
    torque = (
        -ATTITUDE_GAINS["b_omega"] * omega_error
        - ATTITUDE_GAINS["b_r"] * e_r
        - skew(omega_error) @ (P.J_q @ omega_error)
        + skew(omega) @ (P.J_q @ omega)
        - P.J_q
        @ (
            skew(omega_error)
            @ (rotation_error.T @ reference["omega_d"])
            - rotation_error.T @ reference["dot_omega_d"]
        )
        + robust
    )
    psi = 0.5 * float(np.trace(np.eye(3) - rotation_error))
    return torque, psi


def inner_control(
    state: dict[str, np.ndarray],
    control: dict[str, np.ndarray],
    reference_states: list[dict[str, np.ndarray | bool]],
    dt: float,
) -> tuple[np.ndarray, list[dict[str, np.ndarray | bool]], dict[str, np.ndarray]]:
    """Realize outer lift commands with per-UAV attitude torques."""
    lift, _ = recover_lift(state, control)
    torque = np.zeros((P.N, 3))
    psi = np.zeros(P.N)
    next_states = []
    for j in range(P.N):
        magnitude = max(float(np.linalg.norm(lift[j])), 1e-12)
        rotation_desired = desired_attitude(lift[j] / magnitude)
        reference, next_state = filter_reference(
            rotation_desired, dt, reference_states[j]
        )
        torque[j], psi[j] = attitude_torque(
            state["R_j"][j], state["omega_j"][j], reference
        )
        next_states.append(next_state)
    return torque, next_states, {"lift_command": lift, "attitude_error": psi}


def derivative(
    state: dict[str, np.ndarray],
    control: dict[str, np.ndarray],
    attitude_torque_command: np.ndarray,
    disturbance_acceleration: np.ndarray,
    payload_mass: float,
    payload_inertia: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate physical per-UAV and randomized-payload state derivatives."""
    cable = compute_cable_state(state)
    lift, tension = recover_lift(state, control)
    actual_lift = np.linalg.norm(lift, axis=1, keepdims=True) * state["R_j"][:, :, 2]
    dot_v_j = np.zeros((P.N, 3))
    dot_rotation_j = np.zeros((P.N, 3, 3))
    dot_omega_j = np.zeros((P.N, 3))
    for j in range(P.N):
        dot_v_j[j] = (
            actual_lift[j] / P.m_j[j]
            + disturbance_acceleration[j]
            - cable["n"][j] * tension[j] / P.m_j[j]
            + P.g_I.flatten()
        )
        omega_cross = skew(state["omega_j"][j])
        dot_rotation_j[j] = state["R_j"][j] @ omega_cross
        dot_omega_j[j] = P.J_q_inv @ (
            attitude_torque_command[j]
            - omega_cross @ (P.J_q @ state["omega_j"][j])
        )

    true_inertia_inv = np.linalg.inv(payload_inertia)
    rotation = state["R_IP"]
    rotation_inverse = rotation.T
    top = np.zeros((3, P.N))
    bottom = np.zeros((3, P.N))
    for j in range(P.N):
        top[:, j] = P.m_j[j] / payload_mass * cable["n"][j]
        bottom[:, j] = (
            P.m_j[j]
            * true_inertia_inv
            @ skew(P.t_j[j].flatten())
            @ rotation_inverse
            @ cable["n"][j]
        )
    wrench_acceleration = np.vstack([top, bottom]) @ control["tau"]
    omega_p_cross = skew(state["omega_p"])
    gyro = true_inertia_inv @ (
        omega_p_cross @ (payload_inertia @ state["omega_p"])
    )
    return {
        "x_p": state["v_p"],
        "v_p": wrench_acceleration[:3] + P.g_I.flatten(),
        "R_IP": rotation @ omega_p_cross,
        "omega_p": wrench_acceleration[3:] - gyro,
        "x_j": state["v_j"],
        "v_j": dot_v_j,
        "R_j": dot_rotation_j,
        "omega_j": dot_omega_j,
    }


def rk4_step(
    state: dict[str, np.ndarray],
    control: dict[str, np.ndarray],
    attitude_torque_command: np.ndarray,
    disturbance_acceleration: np.ndarray,
    payload_mass: float,
    payload_inertia: np.ndarray,
    dt: float,
) -> dict[str, np.ndarray]:
    """Advance the non-reduced state with zero-order-held commands."""

    def evaluate(value: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return derivative(
            value,
            control,
            attitude_torque_command,
            disturbance_acceleration,
            payload_mass,
            payload_inertia,
        )

    def axpy(
        value: dict[str, np.ndarray],
        slope: dict[str, np.ndarray],
        scale: float,
    ) -> dict[str, np.ndarray]:
        return {key: value[key] + scale * slope[key] for key in value}

    k1 = evaluate(state)
    k2 = evaluate(axpy(state, k1, 0.5 * dt))
    k3 = evaluate(axpy(state, k2, 0.5 * dt))
    k4 = evaluate(axpy(state, k3, dt))
    combined = {
        key: k1[key] + 2.0 * k2[key] + 2.0 * k3[key] + k4[key]
        for key in state
    }
    result = axpy(state, combined, dt / 6.0)
    result["R_IP"] = project_to_SO3(result["R_IP"])
    result["R_j"] = np.stack(
        [project_to_SO3(result["R_j"][j]) for j in range(P.N)]
    )
    return result
