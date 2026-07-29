"""
Plant dynamics, control-affine form (support_document.tex eq: variable_length_
control_affine, lines 401-444).

The paper defines auxiliary controls z~ = z + Av*tau + mu and
f~_|| = f_|| + Al*tau + eta specifically so that the closed-loop dynamics
becomes control-affine and DECOUPLED from the tension-coupling terms:

    dot_v      = z~          (direct -- no Av/mu leftover, by construction)
    ddot_l     = f~_||       (direct -- no Al/eta leftover, by construction)
    [dot_v_p; dot_omega_p] = A_p @ tau + gamma   (payload, unchanged)

The swing/length control law (controller.py) computes z~_c and f~_||,c
directly (eq. 898, 910) -- these ARE z~ and f~_||, not the physical
per-quadrotor thrust z, f_||. Applying them directly here is exactly what
the control-affine form says to do; there is no "recover the physical z"
step for this simulation, and consequently no cross-cable coupling term to
separately cancel (earlier versions of this file simulated the physical
quadrotor-thrust/attitude realization chain instead, which reintroduces
that coupling and needs it cancelled explicitly -- see CLAUDE.md for how
that went and why this is the correct level of abstraction to simulate at
instead).

State (dict of numpy arrays):
    x_p     (3,)     payload position (inertial)
    v_p     (3,)     payload velocity (inertial)
    R_IP    (3,3)    payload attitude (payload frame P -> inertial I)
    omega_p (3,)     payload angular velocity (payload body frame)
    r       (N,2)    cable horizontal projections r_j, one row per cable
    v       (N,2)    cable swing rates v_j = rdot_j
    l       (N,)     cable lengths
    ldot    (N,)     cable length rates

Control input u (dict):
    z_c     (N,2)    commanded z~ (swing channel, eq. 898)
    f_par_c (N,)     commanded f~_|| (length channel, eq. 910)
    tau     (N,)     mass-normalized cable tension tilde_tau_j = tau_j/m_j
                      (eq. 152; wrench-allocation output, eq. 852-862)

No quadrotor-attitude states: the quadrotor attitude tracking loop
(Sec. "Quadrotor Attitude Tracking", eq. 908-936) is a separate, decoupled
inner-loop problem (Sigma_j, eq. 391-400) that this control-affine outer
loop (Sigma_p) assumes is realized -- consistent with how the paper itself
splits Sigma_p and Sigma_j into two independent systems.
"""
import numpy as np
from . import params as P
from .geometry import skew, get_n, project_to_SO3


def initial_state(l0=None, R_IP0=None, r0_lean=1e-3):
    """r0_lean: tiny initial cable lean, see dynamics_matrices/controller docs
    for why exactly r=0 is a singular starting point for the swing geometry."""
    l0 = np.array(P.l0_j) if l0 is None else np.asarray(l0, dtype=float)
    R_IP0 = np.eye(3) if R_IP0 is None else R_IP0
    r0 = np.full((P.N, 2), r0_lean)
    return {
        'x_p': np.zeros(3),
        'v_p': np.zeros(3),
        'R_IP': R_IP0.copy(),
        'omega_p': np.zeros(3),
        'r': r0,
        'v': np.zeros((P.N, 2)),
        'l': l0.copy(),
        'ldot': np.zeros(P.N),
    }


def state_axpy(state, deriv, dt):
    """state + dt * deriv, field by field."""
    return {k: state[k] + dt * deriv[k] for k in state}


def rk4_step(state, u, dt, deriv_fn):
    k1 = deriv_fn(state, u)
    k2 = deriv_fn(state_axpy(state, k1, dt / 2), u)
    k3 = deriv_fn(state_axpy(state, k2, dt / 2), u)
    k4 = deriv_fn(state_axpy(state, k3, dt), u)
    combined = {k: k1[k] + 2 * k2[k] + 2 * k3[k] + k4[k] for k in k1}
    new_state = state_axpy(state, combined, dt / 6)
    new_state['R_IP'] = project_to_SO3(new_state['R_IP'])
    return new_state


def get_Ap(r, R_IP):
    """A_p (eq. 385-388): 6xN, columns [c_j n_j; Y_j t_j^x R_PI n_j]."""
    R_PI = R_IP.T
    top = np.zeros((3, P.N))
    bot = np.zeros((3, P.N))
    for j in range(P.N):
        n_j = get_n(r[j]).flatten()
        top[:, j] = P.c_j[j] * n_j
        bot[:, j] = P.Y_j[j] @ skew(P.t_j[j].flatten()) @ R_PI @ n_j
    return np.vstack([top, bot])


def deriv(state, u):
    x_p, v_p, R_IP, omega_p = state['x_p'], state['v_p'], state['R_IP'], state['omega_p']
    r, v, l, ldot = state['r'], state['v'], state['l'], state['ldot']
    z_c, f_par_c, tau = u['z_c'], u['f_par_c'], u['tau']

    omega_p_x = skew(omega_p)
    gyro_p = P.J_inv @ (omega_p_x @ (P.J @ omega_p))

    Ap = get_Ap(r, R_IP)
    Ap_tau = Ap @ tau   # (6,)

    return {
        'x_p': v_p,
        'v_p': Ap_tau[0:3] + P.g_I.flatten(),
        'R_IP': R_IP @ omega_p_x,
        'omega_p': Ap_tau[3:6] - gyro_p,
        'r': v.copy(),
        'v': z_c,
        'l': ldot.copy(),
        'ldot': f_par_c,
    }
