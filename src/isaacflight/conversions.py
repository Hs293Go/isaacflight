"""Vector/quaternion conversions between ENU-FLU Isaac and NED-FRD aerospace frames.

torch-native and batch-aware (..., 3/4). Isaac Lab returns torch tensors throughout, so
the kernel speaks torch — there is no NumPy backend and no dispatch. NED appears only at
the autopilot/SITL boundary. (The NumPy analytic twin that motivated a dual backend in
isaac-drone-racing lives in the `isaacrace` MWE, not here — see README.)
"""

import torch

SQRT_1_2 = 0.70710678118654757


def vec_enu_ned(v: torch.Tensor) -> torch.Tensor:
    """ENU (East-North-Up) -> NED (North-East-Down). Batch-aware (..., 3)."""
    if v.shape[-1] != 3:
        raise ValueError(f"3D vector expected, got {v.shape[-1]} components")
    return torch.stack([v[..., 1], v[..., 0], -v[..., 2]], dim=-1)


def vec_flu_frd(v: torch.Tensor) -> torch.Tensor:
    """FLU (Forward-Left-Up) -> FRD (Forward-Right-Down). Batch-aware (..., 3)."""
    if v.shape[-1] != 3:
        raise ValueError(f"3D vector expected, got {v.shape[-1]} components")
    return torch.stack([v[..., 0], -v[..., 1], -v[..., 2]], dim=-1)


def quat_aero_isaac(q: torch.Tensor) -> torch.Tensor:
    """Swap a quat between aero (FRD->NED) and Isaac (FLU->ENU). (..., 4).

    This function is self-inverse.
    """
    if q.shape[-1] != 4:
        raise ValueError(
            f"Quaternion (4 components) expected, got {q.shape[-1]} components"
        )

    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return torch.stack(
        [
            -(SQRT_1_2 * (x + y)),
            -(SQRT_1_2 * (x - y)),
            (SQRT_1_2 * (z - w)),
            -(SQRT_1_2 * (z + w)),
        ],
        dim=-1,
    )


def quat_wxyz_to_xyzw(q: torch.Tensor) -> torch.Tensor:
    """Isaac articulation quats are (w, x, y, z); the kernel uses (x, y, z, w)."""
    return q[..., [1, 2, 3, 0]]


def quat_xyzw_to_euler_xyz(q: torch.Tensor) -> torch.Tensor:
    """Intrinsic XYZ (roll, pitch, yaw) from an (x, y, z, w) quat.

    This function matches scipy 'xyz'
    """
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    roll = torch.atan2(2.0 * (x * w + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = torch.asin(torch.clamp(2.0 * (y * w - x * z), -1.0, 1.0))
    yaw = torch.atan2(2.0 * (z * w + x * y), 1.0 - 2.0 * (y * y + z * z))
    return torch.stack([roll, pitch, yaw], dim=-1)


def euler_xyz_to_quat_xyzw(e: torch.Tensor) -> torch.Tensor:
    """Inverse of quat_xyzw_to_euler_xyz; matches scipy from_euler('xyz').as_quat()."""
    r, p, y = e[..., 0] * 0.5, e[..., 1] * 0.5, e[..., 2] * 0.5
    cr, sr = torch.cos(r), torch.sin(r)
    cp, sp = torch.cos(p), torch.sin(p)
    cy, sy = torch.cos(y), torch.sin(y)
    return torch.stack(
        [
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
            cr * cp * cy + sr * sp * sy,
        ],
        dim=-1,
    )


def quat_rotate_xyzw(q: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Rotate vector v by quaternion q=(x, y, z, w). Batch-aware (..., 3/4).

    This function is equivalent to v' = R(q) v
    """
    qv, qw = q[..., :3], q[..., 3:4]
    t = 2.0 * torch.cross(qv, v, dim=-1)
    return v + qw * t + torch.cross(qv, t, dim=-1)
