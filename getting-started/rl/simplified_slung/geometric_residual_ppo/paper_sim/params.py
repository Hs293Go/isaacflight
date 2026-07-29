"""
Physical parameters for the N=3 quadrotor / variable-length-cable / rigid-body
payload system.

Values are copied verbatim from /home/longhao/source/SciTech2027/systems/system_MUAV.py
(the "same parameters as SciTech2027" requested by the user), which uses an
equilateral-triangle tether arrangement with equal quadrotor masses. This
geometry is required, not just convenient: Lemma `lem: config_req` in
support_document.tex (the wrench-allocation lemma used to compute cable
tensions from desired payload accelerations) can only be satisfied for
non-collinear tether points -- a bare N=2 pair is provably unable to satisfy
it (the two positive-weighted tether vectors are forced anti-parallel by the
lemma's first condition, which then makes the payload structurally
underactuated about the line joining them). N=3 with equal masses in an
equilateral triangle satisfies both lemma conditions exactly (verified
numerically: eigenvalues of -sum(a_i c_i m_i t_i^x t_i^x) = [0.5, 0.5, 1.0],
all > 0).
"""
import numpy as np

g = 9.81
g_I = np.array([0., 0., -g]).reshape(3, 1)

# --- Payload ---
m_p = 1.0
J = np.diag([0.6, 0.6, 0.8])
J_inv = np.linalg.inv(J)

# --- Quadrotors (N=3) ---
N = 3
m_j = [1.5, 1.5, 1.5]
c_j = [m / m_p for m in m_j]
Y_j = [m * J_inv for m in m_j]

# Tether points (payload body frame), equilateral triangle, radius t_x
t_x = 1.0
t_j = [
    np.array([t_x, 0., 0.]).reshape(3, 1),
    np.array([-0.5 * t_x, -t_x * np.cos(np.radians(30)), 0.]).reshape(3, 1),
    np.array([-0.5 * t_x, t_x * np.cos(np.radians(30)), 0.]).reshape(3, 1),
]

# Nominal (initial / desired-constant) cable lengths
l0_j = [0.9, 0.9, 0.9]

# --- Quadrotor own attitude dynamics (not specified in SciTech2027; small-UAV
# scale inertia, consistent with the placeholder already used in
# automatica_simulation/utils/numerical_solver.py's drone_attitude_control).
# NOT currently used: the control-affine simulation (dynamics.py) treats the
# quadrotor attitude inner loop (Sigma_j, eq. 391-400) as an idealized,
# perfectly-realized subsystem rather than simulating it -- see CLAUDE.md.
# Kept for a possible future inner-loop-realism extension. ---
J_q = np.diag([0.1, 0.1, 0.3])
J_q_inv = np.linalg.inv(J_q)

# =============================================================================
# Controller gains (nominal simulation; no disturbance/anti-windup terms).
# Chosen by hand for reasonable settling behavior at this physical scale --
# not tuned/verified against the paper (the paper does not give numeric gain
# values).
# =============================================================================

# Payload position channel: s_p = e_v + k_p e_p
gains_pos = dict(k_p=1.0, k_v=1.5, k_s1=2.0)

# Payload attitude channel: s_r = e_omega + k_r/sqrt(2-Psi) e_r
gains_att = dict(k_r=2.0, k_omega=1.5, k_s2=3.0)

# Cable swing channel: zeta_n = zeta_v + k_zeta zeta_r
gains_swing = dict(k_zeta=3.0, k_n=4.0)

# Cable length channel: s_l = ldot + k_l e_l, f_||,c = -k_s_l s_l (eq. 910)
gains_length = dict(k_l=2.0, k_s_l=3.0)

# Quadrotor attitude ISM tracker (eq. 918-924). NOT currently used -- see the
# J_q note above; kept for a possible future inner-loop-realism extension.
gains_quad_att = dict(b_omega=0.6, b_r=1.5, delta_R=0.0, epsilon_R=0.05, c2=1.0)
