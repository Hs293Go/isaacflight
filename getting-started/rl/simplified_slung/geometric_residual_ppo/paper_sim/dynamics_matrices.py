"""
Cable swing/length coupling matrices Av, mu, Al, eta.

Ported from /home/longhao/source/SciTech2027/planners/planner_MUAV.py
(get_Av, get_mu, get_Al, get_eta), which is a verified reference
implementation of support_document.tex eqs. (l_ddot_matrices) [A_l, C_l] and
the pre-substitution swing-velocity equation [eqs. 278-284], for this same
N=3 equilateral-triangle system. Adapted to plain (non-batched) NumPy and
this module's params/geometry.

These matrices satisfy, for the ACTUAL (physical, per-quadrotor-thrust)
dynamics (nominal, no disturbance):
    dot_v_j = z_j        + Av_j @ tau + mu_j     (swing,  z_j = Xi_j f~_perp,j)
    ddot_l  = f_par       + Al   @ tau + eta      (length, f_par,j = n_j^T f_L,j / m_j)

NOT currently used by dynamics.py or controller.py: the simulation runs at
the control-affine level (eq. 401-444), where z~ = z + Av*tau + mu and
f~_|| = f_|| + Al*tau + eta are commanded directly and dot_v = z~,
ddot_l = f~_|| holds with no leftover Av/Al term to cancel. These matrices
describe the *physical* per-quadrotor-thrust dynamics one level below that
(z, f_|| rather than z~, f~_||) -- kept for a possible future inner-loop
(quadrotor-attitude-realism) extension; see CLAUDE.md.
"""
import numpy as np
from . import params as P
from .geometry import skew, get_n, get_Xi, get_Bdot


def get_Av(r, l, R_IP):
    R_PI = R_IP.T
    n = [get_n(r[j]) for j in range(P.N)]
    Xi = [get_Xi(r[j], l[j]) for j in range(P.N)]

    def block(j):
        Pi_v = np.hstack([-Xi[j] @ (P.c_j[i] * n[i]) for i in range(P.N)])
        Psi_v = np.hstack([
            Xi[j] @ R_IP @ skew(P.t_j[j].flatten()) @ P.Y_j[i] @ skew(P.t_j[i].flatten()) @ R_PI @ n[i]
            for i in range(P.N)
        ])
        return Pi_v + Psi_v

    return np.vstack([block(j) for j in range(P.N)])   # (2N, N)


def get_mu(r, v, l, ldot, R_IP, omega_p):
    omega_x = skew(omega_p)
    Jomega = P.J @ omega_p
    Bdot = [get_Bdot(r[j], v[j]) for j in range(P.N)]
    Xi = [get_Xi(r[j], l[j]) for j in range(P.N)]

    def block(j):
        tj_x = skew(P.t_j[j].flatten())
        term1 = -2. * ldot[j] / l[j] * v[j]
        term2 = -Xi[j] @ (l[j] * Bdot[j] @ v[j])
        term3 = -Xi[j] @ R_IP @ tj_x @ P.J_inv @ (omega_x @ Jomega)
        term4 = Xi[j] @ R_IP @ omega_x @ tj_x @ omega_p
        return term1 + term2 + term3 + term4

    return np.concatenate([block(j) for j in range(P.N)])   # (2N,)


def get_Al(r, R_IP):
    R_PI = R_IP.T
    n = [get_n(r[j]).flatten() for j in range(P.N)]

    def row(j):
        Pi_l = np.array([-P.c_j[i] * float(n[j] @ n[i]) for i in range(P.N)])
        Theta_l = np.array([
            float(n[j] @ R_IP @ skew(P.t_j[j].flatten()) @ P.Y_j[i] @ skew(P.t_j[i].flatten()) @ R_PI @ n[i])
            for i in range(P.N)
        ])
        return Pi_l + Theta_l

    return -np.eye(P.N) + np.vstack([row(j) for j in range(P.N)])


def get_eta(r, v, l, R_IP, omega_p):
    omega_x = skew(omega_p)
    Jomega = P.J @ omega_p
    n = [get_n(r[j]).flatten() for j in range(P.N)]
    Bdot = [get_Bdot(r[j], v[j]) for j in range(P.N)]

    def entry(j):
        tj_x = skew(P.t_j[j].flatten())
        term1 = -float(n[j] @ (l[j] * Bdot[j] @ v[j]))
        term2 = -float(n[j] @ R_IP @ tj_x @ P.J_inv @ (omega_x @ Jomega))
        term3 = float(n[j] @ R_IP @ omega_x @ tj_x @ omega_p)
        return term1 + term2 + term3

    return np.array([entry(j) for j in range(P.N)])
