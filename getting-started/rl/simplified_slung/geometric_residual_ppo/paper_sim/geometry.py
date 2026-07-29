"""
Shared SO(3) / cable-geometry helper functions.

get_n, get_B, get_Bdot, get_Xi are ported directly from
/home/longhao/source/SciTech2027/planners/planner_MUAV.py (same physical
system, already-verified reference implementation of support_document.tex
eqs. (def_cable_vector), (B_property), (projection_matrix)).
"""
import numpy as np
from scipy.linalg import expm


def skew(v):
    """3D vector -> 3x3 skew-symmetric matrix."""
    v = np.asarray(v).flatten()
    return np.array([[0., -v[2], v[1]],
                      [v[2], 0., -v[0]],
                      [-v[1], v[0], 0.]])


def vee(S):
    """3x3 skew-symmetric matrix -> 3D vector (inverse of skew)."""
    return np.array([S[2, 1], S[0, 2], S[1, 0]])


def get_n(r):
    """Unit cable direction from 2D horizontal projection. r: (2,1) -> n: (3,1)."""
    r = np.asarray(r).flatten()
    z = np.sqrt(max(1.0 - r @ r, 1e-9))
    return np.array([r[0], r[1], z]).reshape(3, 1)


def get_B(r):
    """B such that ndot = B @ v. r: (2,1) -> B: (3,2)."""
    r = np.asarray(r).flatten()
    z = np.sqrt(max(1.0 - r @ r, 1e-9))
    return np.array([[1., 0.],
                      [0., 1.],
                      [-r[0] / z, -r[1] / z]])


def get_Bdot(r, v):
    """Time derivative of B. r,v: (2,1) -> Bdot: (3,2)."""
    r = np.asarray(r).flatten()
    v = np.asarray(v).flatten()
    z = np.sqrt(max(1.0 - r @ r, 1e-9))
    rdotv = r @ v
    row3 = -((z ** 2) * v + rdotv * r) / (z ** 3)
    return np.array([[0., 0.],
                      [0., 0.],
                      [row3[0], row3[1]]])


def get_Xi(r, l):
    """Xi = (B^T B)^-1 B^T / l.  r: (2,1), l: scalar -> Xi: (2,3)."""
    B = get_B(r)
    return np.linalg.inv(B.T @ B) @ B.T / l


def rotate_by_omega(R, omega, dt):
    """Exact SO(3) update: R_next = R @ expm(skew(omega) * dt)."""
    return R @ expm(skew(omega) * dt)


def project_to_SO3(R):
    """Nearest rotation matrix to R via SVD (drift correction after RK4)."""
    U, _, Vt = np.linalg.svd(R)
    R_proj = U @ Vt
    if np.linalg.det(R_proj) < 0:
        U[:, -1] *= -1
        R_proj = U @ Vt
    return R_proj
