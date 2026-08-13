"""Causal velocity-only uncertainty and disturbance estimator.

Ported from
``/home/fsc-jupiter/Source/Automatica2026Simulation/paper_sim_ude/estimator.py``.
It implements the velocity-only UDE derived for the multi-UAV control-affine
system. The estimate has normalized acceleration units and contains one 3-D
``d_j`` block per cable plus payload force and torque blocks.
"""

from __future__ import annotations

import numpy as np

from . import params as P
from .dynamics import get_Ap
from .geometry import get_B, get_n, get_Xi, skew


def cable_vector_rate(
    r: np.ndarray,
    v: np.ndarray,
    length: np.ndarray,
    length_rate: np.ndarray,
) -> np.ndarray:
    """Return the full 3-D derivative of every cable vector."""
    result = np.zeros((P.N, 3))
    for j in range(P.N):
        n_j = get_n(r[j]).flatten()
        b_j = get_B(r[j])
        result[j] = length_rate[j] * n_j + length[j] * (b_j @ v[j])
    return result


def initial_state() -> dict[str, np.ndarray]:
    """Return zeroed UDE integrator state."""
    return {"q": np.zeros(3 * P.N + 6)}


def estimate(
    state: dict[str, np.ndarray],
    estimator_state: dict[str, np.ndarray],
    gain: float,
) -> dict[str, np.ndarray]:
    """Evaluate the algebraic disturbance estimate from measured velocity."""
    velocity = np.concatenate(
        [
            cable_vector_rate(
                state["r"], state["v"], state["l"], state["ldot"]
            ).reshape(-1),
            state["v_p"],
            state["omega_p"],
        ]
    )
    estimate_vector = gain * velocity - gain * estimator_state["q"]
    return {
        "d_j": estimate_vector[: 3 * P.N].reshape(P.N, 3),
        "d_p": estimate_vector[3 * P.N : 3 * P.N + 3],
        "d_r": estimate_vector[3 * P.N + 3 :],
    }


def _cd_inverse_apply(
    r: np.ndarray,
    length: np.ndarray,
    swing: np.ndarray,
    parallel: np.ndarray,
    payload: np.ndarray,
) -> np.ndarray:
    blocks = []
    for j in range(P.N):
        b_j = get_B(r[j])
        n_j = get_n(r[j]).flatten()
        blocks.append(length[j] * b_j @ swing[j] + n_j * parallel[j])
    return np.concatenate(blocks + [payload])


def _theta_kappa_pi(
    r: np.ndarray,
    length: np.ndarray,
    rotation: np.ndarray,
    omega: np.ndarray,
) -> np.ndarray:
    omega_cross = skew(omega)
    gyro = P.J_inv @ (omega_cross @ (P.J @ omega))
    blocks = []
    for j in range(P.N):
        attachment_cross = skew(P.t_j[j].flatten())
        n_j = get_n(r[j]).flatten()
        b_j = get_B(r[j])
        xi_j = get_Xi(r[j], length[j])
        gyro_term = rotation @ (attachment_cross @ gyro)
        centripetal = rotation @ (omega_cross @ (attachment_cross @ omega))
        theta = xi_j @ (-gyro_term + centripetal)
        kappa = n_j @ (-gyro_term + centripetal)
        blocks.append(length[j] * b_j @ theta + n_j * kappa)
    return np.concatenate(blocks + [np.zeros(6)])


def step(
    state: dict[str, np.ndarray],
    control: dict[str, np.ndarray],
    mu: np.ndarray,
    eta: np.ndarray,
    gain: float,
    dt: float,
    estimator_state: dict[str, np.ndarray],
) -> dict[str, np.ndarray]:
    """Advance the UDE integrator using delayed/noisy measured state."""
    r = state["r"]
    length = state["l"]
    rotation = state["R_IP"]
    omega = state["omega_p"]
    pi_velocity = _theta_kappa_pi(r, length, rotation, omega)
    gyro = P.J_inv @ (skew(omega) @ (P.J @ omega))
    gamma = np.concatenate([P.g_I.flatten(), -gyro])
    applied_payload = get_Ap(r, rotation) @ control["tau"]
    inverse_term = _cd_inverse_apply(
        r,
        length,
        control["z_c"] - np.asarray(mu).reshape(P.N, 2),
        control["f_par_c"] - np.asarray(eta).reshape(P.N),
        applied_payload,
    )
    measured_velocity = np.concatenate(
        [
            cable_vector_rate(
                r, state["v"], length, state["ldot"]
            ).reshape(-1),
            state["v_p"],
            omega,
        ]
    )

    def derivative(q: np.ndarray) -> np.ndarray:
        disturbance = gain * measured_velocity - gain * q
        return (
            disturbance
            + pi_velocity
            + np.concatenate([np.zeros(3 * P.N), gamma])
            + inverse_term
        )

    q = estimator_state["q"]
    k1 = derivative(q)
    k2 = derivative(q + 0.5 * dt * k1)
    k3 = derivative(q + 0.5 * dt * k2)
    k4 = derivative(q + dt * k3)
    return {"q": q + dt * (k1 + 2.0 * k2 + 2.0 * k3 + k4) / 6.0}
