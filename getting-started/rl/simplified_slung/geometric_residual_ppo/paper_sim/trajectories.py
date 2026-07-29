"""
Payload reference trajectories: circle and figure-eight.

Both start at x_p_d(0) = 0 (matching the simulation's initial payload
position, so there is no position jump at t=0) but have nonzero desired
velocity at t=0 -- this is a normal step-velocity-reference test, not a
discontinuity, and the controller is expected to absorb it.

Desired payload attitude is held at identity (level, non-rotating) for both
trajectories -- the payload translates without rotating, a standard choice
for a slung-load demo. Desired cable and quadrotor trajectories are NOT
generated here; the controller derives them online from the wrench
allocation (see controller.py), matching how the paper itself defines them.
"""
import numpy as np


def circle_trajectory(t, r_c=1.5, omega_c=0.3, z0=0.0):
    w = omega_c
    x_p_d = np.array([r_c * (np.cos(w * t) - 1.), r_c * np.sin(w * t), z0])
    v_p_d = np.array([-r_c * w * np.sin(w * t), r_c * w * np.cos(w * t), 0.])
    a_p_d_ff = np.array([-r_c * w ** 2 * np.cos(w * t), -r_c * w ** 2 * np.sin(w * t), 0.])
    return _pack(x_p_d, v_p_d, a_p_d_ff)


def figure8_trajectory(t, A=1.5, omega_c=0.3, z0=0.0):
    w = omega_c
    x_p_d = np.array([A * np.sin(w * t), 0.5 * A * np.sin(2 * w * t), z0])
    v_p_d = np.array([A * w * np.cos(w * t), A * w * np.cos(2 * w * t), 0.])
    a_p_d_ff = np.array([-A * w ** 2 * np.sin(w * t), -2. * A * w ** 2 * np.sin(2 * w * t), 0.])
    return _pack(x_p_d, v_p_d, a_p_d_ff)


def _pack(x_p_d, v_p_d, a_p_d_ff):
    return {
        'x_p_d': x_p_d,
        'v_p_d': v_p_d,
        'a_p_d_ff': a_p_d_ff,
        'R_IP_d': np.eye(3),
        'omega_p_d': np.zeros(3),
        'omegadot_p_d': np.zeros(3),
    }
