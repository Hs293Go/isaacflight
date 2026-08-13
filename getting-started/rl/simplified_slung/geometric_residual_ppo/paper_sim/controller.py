"""
The "proposed control law": Robust Geometric Tracking Control from
support_document.tex Sec. 3.5, nominal (disturbance-free) version, simulated
at the control-affine level (eq. 401-444) -- see dynamics.py's docstring for
why: the swing/length channel's outputs z~_c, f~_||,c (eq. 898, 910) are
auxiliary controls already defined (eq. 401-402) to absorb the cross-cable
tension/rotation coupling, and the closed-loop dynamics is dot_v = z~,
ddot_l = f~_|| exactly -- there is no "recover the physical per-quadrotor
thrust" step needed to simulate this control law, and consequently no
coupling term to separately cancel. (An earlier version of this file
simulated the physical quadrotor-attitude realization chain instead, found
an apparent coupling instability, and added an explicit cancellation for
it -- that was solving a problem created by simulating at the wrong level of
abstraction; see CLAUDE.md.)

Implements, in order:
  - Payload position channel:  e_p, e_v, s_p, a_p,d           (eq. 794-798, 827-838)
  - Payload attitude channel:  Psi, e_r, e_omega, s_r, a_r,d   (Lemma le:attitude_error,
    Appendix F -- CORRECTED signs: Rtilde_dot = -e_omega^x Rtilde,
    e_r = ((Rtilde^T - Rtilde)/2)^vee, dot_e_r WITHOUT leading minus)
  - Desired wrench w_d: a_p,d/a_r,d + g_I / gyroscopic compensation (eq. 839-850)
  - Wrench allocation:         Lemma lem: config_req (eq. 489-502), N=3
    equilateral / equal-mass instantiation (a_j equal, D constant)
  - Cable swing channel:       zeta_v, zeta_r, zeta_n, z~_c    (eq. 888-898)
  - Cable length channel:      s_l, f~_||,c                    (eq. 902-910)

Desired r_j,d / v_j,d are only available online (they depend on the live
wrench allocation, which depends on the current tracking error) -- so their
rates are obtained by a low-pass ("dirty") derivative filter across control
steps, not by precomputing an open-loop reference offline. A raw finite
difference was tried first and found numerically unstable (amplifies fast
feedback-driven content in r_d by ~1/dt^2 when differentiated twice at
simulation rate); see CLAUDE.md.

d_hat_j (eq. 898, 910) is the true external-disturbance estimate (eq. 164's
d_tilde_j) -- zero in this nominal simulation (no observer implemented),
consistent with d_hat_p = d_hat_r = 0 elsewhere in the same control law. At
the control-affine simulation level this is now actually correct (no
coupling term is silently going unrejected by that choice); see CLAUDE.md.
"""

import numpy as np

from . import params as P
from .geometry import skew, vee

E1, E2, E3 = np.eye(3)


# =============================================================================
# One-time wrench-allocation setup (Lemma lem: config_req), N=3 equilateral
# =============================================================================


def _compute_a_and_D():
    a_j = [1.0 / (P.N * P.c_j[i] * P.m_j[i]) for i in range(P.N)]
    M = sum(
        a_j[i]
        * P.c_j[i]
        * P.m_j[i]
        * skew(P.t_j[i].flatten())
        @ skew(P.t_j[i].flatten())
        for i in range(P.N)
    )
    D = np.linalg.inv(M) @ P.J / P.m_p
    return a_j, D


A_J, D_MAT = _compute_a_and_D()

# Dirty-derivative filter time constant for v_j,d = d(r_j,d)/dt and
# dot_v_j,d -- see module docstring.
TAU_FILT = 0.08


def _dirty_derivative(x, x_prev, dxdt_prev, dt, tau=TAU_FILT):
    beta = (2.0 * tau - dt) / (2.0 * tau + dt)
    return beta * dxdt_prev + (1.0 - beta) * (x - x_prev) / dt


# =============================================================================
# Controller memory (filter state for online-only desired signals)
# =============================================================================


def initial_controller_state():
    return {
        "r_d_prev": np.zeros((P.N, 2)),
        "v_d_prev": np.zeros((P.N, 2)),
        "dot_v_d_prev": np.zeros((P.N, 2)),
        "initialized": False,
    }


# =============================================================================
# Main control law
# =============================================================================


def compute_control(state, traj, cstate, dt, d_hat=None):
    """
    state : plant state dict (see dynamics.py)
    traj  : desired payload trajectory dict at current time, keys:
            x_p_d, v_p_d, a_p_d_ff, R_IP_d, omega_p_d, omegadot_p_d
    cstate: controller memory dict (see initial_controller_state)
    dt    : control period
    d_hat : optional bounded payload disturbance estimate with ``d_p`` and
            ``d_r`` acceleration channels. Omitting it recovers the nominal
            geometric controller exactly. Cable ``d_j`` compensation remains
            outside this function because PPO gates it per cable.

    Returns (u, cstate_next, info) where u = {z_c, f_par_c, tau} is fed to
    dynamics.deriv directly (control-affine form) and info carries tracking
    errors for logging/plotting.
    """
    x_p, v_p, R_IP, omega_p = (
        state["x_p"],
        state["v_p"],
        state["R_IP"],
        state["omega_p"],
    )
    r, v, length = state["r"], state["v"], state["l"]
    if d_hat is None:
        d_hat = {"d_p": np.zeros(3), "d_r": np.zeros(3)}

    # ---------------- Payload position channel ----------------
    e_p = x_p - traj["x_p_d"]
    e_v = v_p - traj["v_p_d"]
    s_p = e_v + P.gains_pos["k_p"] * e_p
    # w_p,d (eq. 846): -g_I cancels the true dynamics' +g_I (eq. 189, nominal).
    a_p_d = (
        traj["a_p_d_ff"]
        - P.gains_pos["k_p"] * e_p
        - P.gains_pos["k_v"] * e_v
        - P.gains_pos["k_s1"] * s_p
        - P.g_I.flatten()
        - d_hat["d_p"]
    )

    # ---------------- Payload attitude channel ----------------
    Rtilde = R_IP.T @ traj["R_IP_d"]
    Psi = 0.5 * np.trace(np.eye(3) - Rtilde)
    Psi = np.clip(Psi, 1e-6, 2.0 - 1e-6)  # keep sqrt(2-Psi) and Psi>0 well defined
    e_r = vee((Rtilde.T - Rtilde) / 2.0)
    omega_tilde_d = Rtilde @ traj["omega_p_d"]
    e_omega = omega_p - omega_tilde_d
    s_r = e_omega + P.gains_att["k_r"] / np.sqrt(2.0 - Psi) * e_r

    # dot_e_r, CORRECTED (no leading minus -- see Appendix F Statement (iii) fix)
    dot_e_r = 0.5 * (np.trace(Rtilde) * np.eye(3) - Rtilde) @ e_omega

    # w_r,d (eq. 847): +J^-1 omega_p^x J omega_p cancels the true dynamics'
    # -J^-1 omega_p^x J omega_p (eq. 190, nominal).
    a_r_d = (
        -skew(e_omega) @ Rtilde @ traj["omega_p_d"]
        + Rtilde @ traj["omegadot_p_d"]
        - P.gains_att["k_r"]
        * ((2.0 - Psi) * dot_e_r + e_r * (e_r @ e_omega))
        / (2.0 - Psi) ** 1.5
        - P.gains_att["k_s2"] * s_r
        - P.gains_att["k_omega"] * e_omega
        + P.J_inv @ (skew(omega_p) @ (P.J @ omega_p))
        - d_hat["d_r"]
    )

    # ---------------- Wrench allocation (Lemma lem: config_req) ----------------
    # tau_d is the mass-normalized tension tilde_tau_j = tau_j/m_j (eq. 152)
    # -- by construction sum_j c_j n_j,d tau_d[j] = a_p_d exactly, which only
    # matches the payload dynamics (dot_v_p = sum c_i n_i tilde_tau_i + g_I)
    # if used unnormalized downstream.
    r_d = np.zeros((P.N, 2))
    tau_d = np.zeros(P.N)
    for j in range(P.N):
        Tj = (
            A_J[j]
            * P.m_j[j]
            * (a_p_d + R_IP @ skew(P.t_j[j].flatten()) @ D_MAT @ a_r_d)
        )
        tau_j = np.linalg.norm(Tj)
        tau_d[j] = tau_j
        n_jd = Tj / tau_j
        r_d[j] = n_jd[0:2]

    if not cstate["initialized"]:
        cstate = dict(cstate)
        cstate["r_d_prev"] = r_d.copy()
        cstate["initialized"] = True

    v_d = _dirty_derivative(r_d, cstate["r_d_prev"], cstate["v_d_prev"], dt)
    dot_v_d = _dirty_derivative(v_d, cstate["v_d_prev"], cstate["dot_v_d_prev"], dt)

    # ---------------- Cable swing channel (eq. 898) ----------------
    zeta_v = v - v_d
    zeta_r = r - r_d
    zeta_n = zeta_v + P.gains_swing["k_zeta"] * zeta_r
    z_c = dot_v_d - P.gains_swing["k_zeta"] * zeta_v - P.gains_swing["k_n"] * zeta_n

    # ---------------- Cable length channel (eq. 910) ----------------
    l_d = np.array(P.l0_j)
    e_l = length - l_d
    s_l = state["ldot"] + P.gains_length["k_l"] * e_l
    f_par_c = -P.gains_length["k_s_l"] * s_l

    u = {"z_c": z_c, "f_par_c": f_par_c, "tau": tau_d}

    cstate_next = {
        "r_d_prev": r_d,
        "v_d_prev": v_d,
        "dot_v_d_prev": dot_v_d,
        "initialized": True,
    }

    info = {
        "e_p": e_p,
        "e_v": e_v,
        "Psi": Psi,
        "e_r": e_r,
        "e_omega": e_omega,
        "e_l": e_l,
        "zeta_r": zeta_r,
        "tau": tau_d,
    }

    return u, cstate_next, info
