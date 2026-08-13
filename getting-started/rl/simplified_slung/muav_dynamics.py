"""Analytical multi-drone slung-load dynamics matched to the SciTech CCM MUAV task.

This research-only model mirrors the fixed-length reduced plant used by
``/home/fsc-jupiter/Source/SciTech-2027-CCM`` for the multi-UAV payload-
attitude controller. The state and reference/control ordering intentionally
match that repo's ``system_MUAV.py`` and ``planner_MUAV.py``:

``[v1(2), v2(2), v3(2), v_p(3), omega_p(3), r1(2), r2(2), r3(2), x_p(3), R_IP(9)]``

The control is

``[z1(2), z2(2), z3(2), tau_tilde(3)]``.

Cable lengths stay fixed at ``0.9 m`` here because that is the exact CCM
training plant. Variable-length cable dynamics remain a separate research step.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch


@dataclass
class MuavModelCfg:
    """Configuration for the analytical MUAV PPO prototype."""

    dt: float = 0.01
    gravity: float = 9.81
    episode_length_s: float = 10.0 * math.pi
    trajectory: str = "circular"
    radius: float = 1.5
    omega_c: float = 0.2
    gate_height_amplitude: float = 0.5
    gate_height_offset: float = 1.0
    payload_mass: float = 1.0
    payload_inertia_xx: float = 0.6
    payload_inertia_yy: float = 0.6
    payload_inertia_zz: float = 0.8
    drone_mass: float = 1.5
    tether_anchor_x: float = 1.0
    cable_length: float = 0.9
    z_action_max: float = 2.5
    tau_min: float = 0.25
    tau_max: float = 4.0
    hard_r_norm: float = 0.85
    max_payload_error: float = 6.0
    max_omega_norm: float = 8.0
    init_v_err: float = 0.01
    init_vp_err: float = 0.05
    init_omega_err: float = 0.02
    init_r_err: float = 0.02
    init_pos_err: float = 0.15
    init_euler_err: float = 0.04
    reset_curriculum_initial_scale: float = 0.05
    reset_curriculum_env_steps: int = 20_000_000

    @property
    def num_drones(self) -> int:
        """Number of quadrotors in the reduced model."""
        return 3

    @property
    def state_dim(self) -> int:
        """Flat state dimension."""
        return 30

    @property
    def action_dim(self) -> int:
        """Direct control action dimension."""
        return 9

    @property
    def max_episode_length(self) -> int:
        """Maximum episode length in integration steps."""
        return round(self.episode_length_s / self.dt)


@dataclass
class MuavReference:
    """Reference state/control pair and its structured views."""

    state: torch.Tensor
    control: torch.Tensor
    cable_velocity: torch.Tensor
    payload_velocity: torch.Tensor
    payload_omega: torch.Tensor
    cable_position: torch.Tensor
    payload_position: torch.Tensor
    rotation: torch.Tensor


def _constants(
    cfg: MuavModelCfg, device: torch.device, dtype: torch.dtype
) -> dict[str, torch.Tensor]:
    masses = torch.full((cfg.num_drones,), cfg.drone_mass, device=device, dtype=dtype)
    payload_mass = torch.tensor(cfg.payload_mass, device=device, dtype=dtype)
    c = masses / payload_mass
    inertia_diag = torch.tensor(
        [
            cfg.payload_inertia_xx,
            cfg.payload_inertia_yy,
            cfg.payload_inertia_zz,
        ],
        device=device,
        dtype=dtype,
    )
    j = torch.diag(inertia_diag)
    j_inv = torch.diag(1.0 / inertia_diag)
    tx = torch.tensor(cfg.tether_anchor_x, device=device, dtype=dtype)
    cos30 = torch.tensor(math.cos(math.radians(30.0)), device=device, dtype=dtype)
    t = torch.stack(
        [
            torch.stack([tx, torch.tensor(0.0, device=device, dtype=dtype), torch.tensor(0.0, device=device, dtype=dtype)]),
            torch.stack([-0.5 * tx, -tx * cos30, torch.tensor(0.0, device=device, dtype=dtype)]),
            torch.stack([-0.5 * tx, tx * cos30, torch.tensor(0.0, device=device, dtype=dtype)]),
        ],
        dim=0,
    )
    lengths = torch.full((cfg.num_drones,), cfg.cable_length, device=device, dtype=dtype)
    y = masses[:, None, None] * j_inv
    a = 1.0 / (3.0 * c * masses)
    d_pre = torch.zeros(3, 3, device=device, dtype=dtype)
    for i in range(cfg.num_drones):
        d_pre = d_pre + a[i] * c[i] * masses[i] * (_skew_single(t[i]) @ _skew_single(t[i]))
    d = torch.linalg.solve(d_pre, j / payload_mass)
    return {
        "masses": masses,
        "payload_mass": payload_mass,
        "c": c,
        "J": j,
        "J_inv": j_inv,
        "t": t,
        "lengths": lengths,
        "Y": y,
        "a": a,
        "D": d,
    }


def _skew_single(v: torch.Tensor) -> torch.Tensor:
    """Return the skew matrix of a single 3-vector."""
    return torch.tensor(
        [
            [0.0, -v[2], v[1]],
            [v[2], 0.0, -v[0]],
            [-v[1], v[0], 0.0],
        ],
        device=v.device,
        dtype=v.dtype,
    )


def skew(v: torch.Tensor) -> torch.Tensor:
    """Return the skew matrices of batched 3-vectors."""
    zeros = torch.zeros_like(v[..., 0])
    row0 = torch.stack([zeros, -v[..., 2], v[..., 1]], dim=-1)
    row1 = torch.stack([v[..., 2], zeros, -v[..., 0]], dim=-1)
    row2 = torch.stack([-v[..., 1], v[..., 0], zeros], dim=-1)
    return torch.stack([row0, row1, row2], dim=-2)


def _rotation_vector_to_matrix(rotvec: torch.Tensor) -> torch.Tensor:
    """Exponential map from ``so(3)`` to ``SO(3)``."""
    theta = rotvec.norm(dim=-1, keepdim=True)
    theta2 = theta.square()
    eye = torch.eye(3, device=rotvec.device, dtype=rotvec.dtype).expand(
        rotvec.shape[0], 3, 3
    )
    k = skew(rotvec)
    s1 = torch.where(
        theta > 1e-6,
        torch.sin(theta) / theta,
        1.0 - theta2 / 6.0 + theta2 * theta2 / 120.0,
    )
    s2 = torch.where(
        theta > 1e-6,
        (1.0 - torch.cos(theta)) / theta2.clamp_min(1e-12),
        0.5 - theta2 / 24.0 + theta2 * theta2 / 720.0,
    )
    return eye + s1[..., None] * k + s2[..., None] * (k @ k)


def euler_xyz_to_matrix(euler_xyz: torch.Tensor) -> torch.Tensor:
    """Return the XYZ Euler rotation matrices."""
    roll, pitch, yaw = euler_xyz.unbind(dim=-1)
    cx, sx = torch.cos(roll), torch.sin(roll)
    cy, sy = torch.cos(pitch), torch.sin(pitch)
    cz, sz = torch.cos(yaw), torch.sin(yaw)
    rx = torch.stack(
        [
            torch.stack([torch.ones_like(cx), torch.zeros_like(cx), torch.zeros_like(cx)], dim=-1),
            torch.stack([torch.zeros_like(cx), cx, -sx], dim=-1),
            torch.stack([torch.zeros_like(cx), sx, cx], dim=-1),
        ],
        dim=-2,
    )
    ry = torch.stack(
        [
            torch.stack([cy, torch.zeros_like(cy), sy], dim=-1),
            torch.stack([torch.zeros_like(cy), torch.ones_like(cy), torch.zeros_like(cy)], dim=-1),
            torch.stack([-sy, torch.zeros_like(cy), cy], dim=-1),
        ],
        dim=-2,
    )
    rz = torch.stack(
        [
            torch.stack([cz, -sz, torch.zeros_like(cz)], dim=-1),
            torch.stack([sz, cz, torch.zeros_like(cz)], dim=-1),
            torch.stack([torch.zeros_like(cz), torch.zeros_like(cz), torch.ones_like(cz)], dim=-1),
        ],
        dim=-2,
    )
    return rx @ ry @ rz


def rotation_error(current: torch.Tensor, desired: torch.Tensor) -> torch.Tensor:
    """Return the standard geometric attitude error vector."""
    err_mat = desired.transpose(-1, -2) @ current - current.transpose(-1, -2) @ desired
    return 0.5 * torch.stack(
        [err_mat[:, 2, 1], err_mat[:, 0, 2], err_mat[:, 1, 0]], dim=-1
    )


def cable_direction(r: torch.Tensor) -> torch.Tensor:
    """Return cable directions from the 2D chart coordinates."""
    z = torch.sqrt((1.0 - r.square().sum(dim=-1)).clamp_min(1e-8))
    return torch.cat([r, z[..., None]], dim=-1)


def _cable_kinematics(n: torch.Tensor, n_dot: torch.Tensor, n_ddot: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return n[..., :2], n_dot[..., :2], n_ddot[..., :2]


def _compute_wrench_derivatives(
    payload_accel: torch.Tensor,
    payload_jerk: torch.Tensor,
    payload_snap: torch.Tensor,
    omega: torch.Tensor,
    omega_dot: torch.Tensor,
    omega_ddot: torch.Tensor,
    omega_dddot: torch.Tensor,
    constants: dict[str, torch.Tensor],
    cfg: MuavModelCfg,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    g_i = payload_accel.new_tensor([0.0, 0.0, -cfg.gravity]).expand_as(payload_accel)
    j = constants["J"].expand(payload_accel.shape[0], 3, 3)
    j_inv = constants["J_inv"].expand_as(j)
    sx = skew(omega)
    sxd = skew(omega_dot)
    sxdd = skew(omega_ddot)
    omega_col = omega[..., None]
    omega_dot_col = omega_dot[..., None]
    omega_ddot_col = omega_ddot[..., None]

    w1 = payload_accel - g_i
    w2 = omega_dot + (j_inv @ (sx @ (j @ omega_col))).squeeze(-1)

    w1_dot = payload_jerk
    w2_dot = omega_ddot + (
        j_inv
        @ (
            sxd @ (j @ omega_col)
            + sx @ (j @ omega_dot_col)
        )
    ).squeeze(-1)

    w1_ddot = payload_snap
    w2_ddot = omega_dddot + (
        j_inv
        @ (
            sxdd @ (j @ omega_col)
            + 2.0 * sxd @ (j @ omega_dot_col)
            + sx @ (j @ omega_ddot_col)
        )
    ).squeeze(-1)
    return (
        torch.cat([w1, w2], dim=-1),
        torch.cat([w1_dot, w2_dot], dim=-1),
        torch.cat([w1_ddot, w2_ddot], dim=-1),
    )


def _tension_allocation(
    idx: int,
    rotation: torch.Tensor,
    omega: torch.Tensor,
    omega_dot: torch.Tensor,
    wrench: torch.Tensor,
    wrench_dot: torch.Tensor,
    wrench_ddot: torch.Tensor,
    constants: dict[str, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    w1, w2 = wrench[:, :3], wrench[:, 3:]
    w1_dot, w2_dot = wrench_dot[:, :3], wrench_dot[:, 3:]
    w1_ddot, w2_ddot = wrench_ddot[:, :3], wrench_ddot[:, 3:]
    t_i = constants["t"][idx]
    st_d = _skew_single(t_i) @ constants["D"]
    batch = rotation.shape[0]
    st_d_batch = st_d.expand(batch, 3, 3)
    omega_x = skew(omega)
    omega_dot_x = skew(omega_dot)
    coeff = constants["a"][idx] * constants["masses"][idx]

    tau_vec = coeff * (
        w1
        + (rotation @ (st_d_batch @ w2[..., None])).squeeze(-1)
    )
    tau = tau_vec.norm(dim=-1).clamp_min(1e-6)
    n = tau_vec / tau[:, None]

    tau_vec_dot = coeff * (
        w1_dot
        + (
            rotation
            @ (omega_x @ (st_d_batch @ w2[..., None]) + st_d_batch @ w2_dot[..., None])
        ).squeeze(-1)
    )

    eye = torch.eye(3, device=rotation.device, dtype=rotation.dtype).expand(batch, 3, 3)
    proj = eye - n[..., None] @ n[:, None, :]
    tau_dot = (n * tau_vec_dot).sum(dim=-1)
    n_dot = (proj @ tau_vec_dot[..., None]).squeeze(-1) / tau[:, None]

    tau_vec_ddot = coeff * (
        w1_ddot
        + (
            rotation
            @ (
                (omega_x @ omega_x + omega_dot_x) @ (st_d_batch @ w2[..., None])
                + 2.0 * omega_x @ (st_d_batch @ w2_dot[..., None])
                + st_d_batch @ w2_ddot[..., None]
            )
        ).squeeze(-1)
    )
    d_proj_tau_dot = (
        (n_dot[..., None] @ n[:, None, :] + n[..., None] @ n_dot[:, None, :])
        @ tau_vec_dot[..., None]
    ).squeeze(-1)
    n_ddot = (
        (proj @ tau_vec_ddot[..., None]).squeeze(-1)
        - tau_dot[:, None] * n_dot
        - d_proj_tau_dot
    ) / tau[:, None]
    return tau, n, n_dot, n_ddot


def reference(time_s: torch.Tensor, cfg: MuavModelCfg) -> MuavReference:
    """Evaluate the MUAV reference trajectory from the SciTech CCM task."""
    device, dtype = time_s.device, time_s.dtype
    constants = _constants(cfg, device, dtype)
    w = cfg.omega_c
    c = torch.cos(w * time_s)
    s = torch.sin(w * time_s)
    if cfg.trajectory == "hover":
        x_p = torch.zeros(time_s.shape[0], 3, device=device, dtype=dtype)
        v_p = torch.zeros_like(x_p)
        vdot_p = torch.zeros_like(x_p)
        vddot_p = torch.zeros_like(x_p)
        vdddot_p = torch.zeros_like(x_p)
        rotation = torch.eye(3, device=device, dtype=dtype).expand(time_s.shape[0], 3, 3)
        omega = torch.zeros_like(x_p)
        omega_dot = torch.zeros_like(x_p)
        omega_ddot = torch.zeros_like(x_p)
        omega_dddot = torch.zeros_like(x_p)
    elif cfg.trajectory == "circular":
        x_p = torch.stack([cfg.radius * c, cfg.radius * s, torch.zeros_like(c)], dim=-1)
        v_p = torch.stack([-cfg.radius * w * s, cfg.radius * w * c, torch.zeros_like(c)], dim=-1)
        vdot_p = torch.stack(
            [-cfg.radius * w**2 * c, -cfg.radius * w**2 * s, torch.zeros_like(c)],
            dim=-1,
        )
        vddot_p = torch.stack(
            [cfg.radius * w**3 * s, -cfg.radius * w**3 * c, torch.zeros_like(c)],
            dim=-1,
        )
        vdddot_p = torch.stack(
            [cfg.radius * w**4 * c, cfg.radius * w**4 * s, torch.zeros_like(c)],
            dim=-1,
        )
        rotation = torch.eye(3, device=device, dtype=dtype).expand(time_s.shape[0], 3, 3)
        omega = torch.zeros_like(x_p)
        omega_dot = torch.zeros_like(x_p)
        omega_ddot = torch.zeros_like(x_p)
        omega_dddot = torch.zeros_like(x_p)
    elif cfg.trajectory in ("circular_yaw_aligned", "circular_gate"):
        z = torch.zeros_like(c)
        zd = torch.zeros_like(c)
        zdd = torch.zeros_like(c)
        zddd = torch.zeros_like(c)
        if cfg.trajectory == "circular_gate":
            phase = math.pi + w * time_s
            z = cfg.gate_height_amplitude * torch.cos(phase) + cfg.gate_height_offset
            zd = -cfg.gate_height_amplitude * w * torch.sin(phase)
            zdd = -cfg.gate_height_amplitude * w**2 * torch.cos(phase)
            zddd = cfg.gate_height_amplitude * w**3 * torch.sin(phase)
        x_p = torch.stack([cfg.radius * c, cfg.radius * s, z], dim=-1)
        v_p = torch.stack([-cfg.radius * w * s, cfg.radius * w * c, zd], dim=-1)
        vdot_p = torch.stack(
            [-cfg.radius * w**2 * c, -cfg.radius * w**2 * s, zdd],
            dim=-1,
        )
        vddot_p = torch.stack(
            [cfg.radius * w**3 * s, -cfg.radius * w**3 * c, zddd],
            dim=-1,
        )
        vdddot_p = torch.stack(
            [cfg.radius * w**4 * c, cfg.radius * w**4 * s, cfg.gate_height_amplitude * w**4 * torch.cos(math.pi + w * time_s) if cfg.trajectory == "circular_gate" else torch.zeros_like(c)],
            dim=-1,
        )
        yaw = w * time_s
        cy, sy = torch.cos(yaw), torch.sin(yaw)
        rotation = torch.stack(
            [
                torch.stack([cy, -sy, torch.zeros_like(cy)], dim=-1),
                torch.stack([sy, cy, torch.zeros_like(cy)], dim=-1),
                torch.stack([torch.zeros_like(cy), torch.zeros_like(cy), torch.ones_like(cy)], dim=-1),
            ],
            dim=-2,
        )
        omega = torch.stack(
            [torch.zeros_like(c), torch.zeros_like(c), torch.full_like(c, w)], dim=-1
        )
        omega_dot = torch.zeros_like(x_p)
        omega_ddot = torch.zeros_like(x_p)
        omega_dddot = torch.zeros_like(x_p)
    else:
        raise ValueError(
            f"unknown MUAV trajectory '{cfg.trajectory}'"
        )

    wrench, wrench_dot, wrench_ddot = _compute_wrench_derivatives(
        vdot_p,
        vddot_p,
        vdddot_p,
        omega,
        omega_dot,
        omega_ddot,
        omega_dddot,
        constants,
        cfg,
    )
    tau_list = []
    n_list = []
    n_dot_list = []
    n_ddot_list = []
    for i in range(cfg.num_drones):
        tau_i, n_i, n_dot_i, n_ddot_i = _tension_allocation(
            i,
            rotation,
            omega,
            omega_dot,
            wrench,
            wrench_dot,
            wrench_ddot,
            constants,
        )
        tau_list.append(tau_i)
        n_list.append(n_i)
        n_dot_list.append(n_dot_i)
        n_ddot_list.append(n_ddot_i)
    tau = torch.stack(tau_list, dim=1)
    n = torch.stack(n_list, dim=1)
    n_dot = torch.stack(n_dot_list, dim=1)
    n_ddot = torch.stack(n_ddot_list, dim=1)
    cable_position, cable_velocity, cable_accel = _cable_kinematics(n, n_dot, n_ddot)
    state = pack_state(
        cable_velocity,
        v_p,
        omega,
        cable_position,
        x_p,
        rotation,
    )
    control = pack_control(cable_accel, tau)
    return MuavReference(
        state=state,
        control=control,
        cable_velocity=cable_velocity,
        payload_velocity=v_p,
        payload_omega=omega,
        cable_position=cable_position,
        payload_position=x_p,
        rotation=rotation,
    )


def pack_state(
    cable_velocity: torch.Tensor,
    payload_velocity: torch.Tensor,
    payload_omega: torch.Tensor,
    cable_position: torch.Tensor,
    payload_position: torch.Tensor,
    rotation: torch.Tensor,
) -> torch.Tensor:
    """Pack structured MUAV state tensors into the CCM ordering."""
    return torch.cat(
        [
            cable_velocity.reshape(cable_velocity.shape[0], -1),
            payload_velocity,
            payload_omega,
            cable_position.reshape(cable_position.shape[0], -1),
            payload_position,
            rotation.reshape(rotation.shape[0], -1),
        ],
        dim=-1,
    )


def unpack_state(state: torch.Tensor) -> dict[str, torch.Tensor]:
    """Unpack the MUAV flat state into structured tensors."""
    return {
        "cable_velocity": state[:, 0:6].reshape(-1, 3, 2),
        "payload_velocity": state[:, 6:9],
        "payload_omega": state[:, 9:12],
        "cable_position": state[:, 12:18].reshape(-1, 3, 2),
        "payload_position": state[:, 18:21],
        "rotation": state[:, 21:30].reshape(-1, 3, 3),
    }


def pack_control(cable_accel: torch.Tensor, tension_specific: torch.Tensor) -> torch.Tensor:
    """Pack control tensors into the CCM ordering."""
    return torch.cat(
        [
            cable_accel.reshape(cable_accel.shape[0], -1),
            tension_specific,
        ],
        dim=-1,
    )


def unpack_control(control: torch.Tensor) -> dict[str, torch.Tensor]:
    """Unpack the MUAV control vector into structured tensors."""
    return {
        "cable_accel": control[:, 0:6].reshape(-1, 3, 2),
        "tension_specific": control[:, 6:9],
    }


def payload_coupling(
    cable_position: torch.Tensor,
    rotation: torch.Tensor,
    cfg: MuavModelCfg,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cable directions and the payload coupling matrix ``Ap``."""
    constants = _constants(cfg, cable_position.device, cable_position.dtype)
    direction = cable_direction(cable_position)
    rotation_pi = rotation.transpose(-1, -2)
    ap_blocks = []
    for i in range(cfg.num_drones):
        torque_block = (
            constants["Y"][i].expand(cable_position.shape[0], 3, 3)
            @ (
                _skew_single(constants["t"][i])
                .expand(cable_position.shape[0], 3, 3)
                @ (rotation_pi @ direction[:, i, :, None])
            )
        ).squeeze(-1)
        ap_blocks.append(
            torch.cat(
                [
                    constants["c"][i] * direction[:, i],
                    torque_block,
                ],
                dim=-1,
            )
        )
    ap = torch.stack(ap_blocks, dim=-1)
    return direction, ap


def dynamics(state: torch.Tensor, control: torch.Tensor, cfg: MuavModelCfg) -> dict[str, torch.Tensor]:
    """Evaluate the analytical MUAV state derivatives."""
    st = unpack_state(state)
    ctrl = unpack_control(control)
    direction, ap = payload_coupling(st["cable_position"], st["rotation"], cfg)
    gravity = state.new_tensor([0.0, 0.0, -cfg.gravity]).expand(state.shape[0], 3)
    constants = _constants(cfg, state.device, state.dtype)
    j = constants["J"].expand(state.shape[0], 3, 3)
    j_inv = constants["J_inv"].expand_as(j)
    omega = st["payload_omega"]
    omega_col = omega[..., None]
    cross_term = (skew(omega) @ (j @ omega_col)).squeeze(-1)
    payload_accel = gravity + (ap[:, 0:3, :] @ ctrl["tension_specific"][..., None]).squeeze(-1)
    omega_dot = -(j_inv @ cross_term[..., None]).squeeze(-1) + (
        ap[:, 3:6, :] @ ctrl["tension_specific"][..., None]
    ).squeeze(-1)
    return {
        "cable_velocity_dot": ctrl["cable_accel"],
        "payload_velocity_dot": payload_accel,
        "payload_omega_dot": omega_dot,
        "cable_position_dot": st["cable_velocity"],
        "payload_position_dot": st["payload_velocity"],
        "direction": direction,
    }


def integrate_step(state: torch.Tensor, control: torch.Tensor, cfg: MuavModelCfg) -> torch.Tensor:
    """Advance the MUAV state one semi-implicit Euler step."""
    st = unpack_state(state)
    deriv = dynamics(state, control, cfg)
    cable_velocity = st["cable_velocity"] + cfg.dt * deriv["cable_velocity_dot"]
    payload_velocity = st["payload_velocity"] + cfg.dt * deriv["payload_velocity_dot"]
    payload_omega = st["payload_omega"] + cfg.dt * deriv["payload_omega_dot"]
    cable_position = st["cable_position"] + cfg.dt * cable_velocity
    payload_position = st["payload_position"] + cfg.dt * payload_velocity
    rotation = st["rotation"] @ _rotation_vector_to_matrix(cfg.dt * payload_omega)
    return pack_state(
        cable_velocity,
        payload_velocity,
        payload_omega,
        cable_position,
        payload_position,
        rotation,
    )
