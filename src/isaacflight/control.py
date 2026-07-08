"""PDController: a non-RL cascaded geometric controller, as a kernel `Backend`.

A torch-native, batch-native port of quadsim's `control.PDController` (Lee et al.
geometric control), built on the `so3` library. Each step it reads the `State` and emits
an `Actuation`:

    Loop 1 (position/velocity + integral)  ->  desired thrust [N] + desired attitude
    Loop 2 (SO(3) attitude error)  ->  desired body angular accel -> torque via inertia
    Allocation ([Fz, tau_x, tau_y] -> per-rotor) + yaw couple -> Actuation

The attitude loop is INERTIA-AWARE: it commands an angular acceleration and converts
it to a torque through the body inertia (plus the gyroscopic term), so the gains are
frequencies (1/s^2, 1/s) and airframe-independent -- the same gains hold a 0.5 kg
racer and a heavier craft (raw torque gains do not).

Frames (see `state.py`): position/velocity ENU world; attitude FLU-body <- ENU-world;
angular velocity FLU body. Thrust acts along body +Z (FLU up); torque is body-frame.
The non-RL counterpart to an RL `Backend`: same data contract, no blocking round-trip,
batch-native so one controller can hold N vehicles.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch

from isaacflight import so3
from isaacflight.actuation import Actuation
from isaacflight.backends import Backend

if TYPE_CHECKING:
    from isaacflight.state import State


class PDController(Backend):
    """Two-loop geometric position/attitude controller; emits a batched `Actuation`."""

    def __init__(
        self,
        rotor_x: torch.Tensor | tuple[float, ...],
        rotor_y: torch.Tensor | tuple[float, ...],
        mass: torch.Tensor | float,
        dt: float,
        inertia: torch.Tensor | tuple[float, float, float],
        position: tuple[float, float, float] = (0.0, 0.0, 1.5),
        yaw: float = 0.0,
        gravity: float = 9.81,
        kp: tuple[float, float, float] = (6.0, 6.0, 8.0),
        kv: tuple[float, float, float] = (4.0, 4.0, 8.0),
        ki: tuple[float, float, float] = (0.8, 0.8, 1.0),
        kr: tuple[float, float, float] = (120.0, 120.0, 40.0),
        kw: tuple[float, float, float] = (16.0, 16.0, 8.0),
        i_limit: float = 1.0,
        i_band: float = 0.3,
        tilt_max: float = 0.52,
        tilt_limit: bool = True,
    ):
        """Construct the controller.

        Args:
            rotor_x: (n_rotors,) body-FLU x offset [m] -- builds the force-at-links
                allocation [Fz, tau_x, tau_y] -> per-rotor thrust.
            rotor_y: (n_rotors,) body-FLU y rotor offset [m].
            mass: vehicle mass [kg] for the gravity feed-forward; scalar or (n,).
            dt: control period [s] (physics step), used to integrate the position error.
            inertia: body principal inertia (3,) [Ixx, Iyy, Izz] kg.m^2, for the
                angular-accel -> torque map (gains stay airframe-independent).
            position: initial ENU position setpoint [m].
            yaw: initial yaw setpoint [rad].
            gravity: gravitational acceleration [m/s^2].
            kp: position-error gains (3,), ENU specific-force.
            kv: velocity-error gains (3,), ENU.
            ki: integral gains (3,), ENU.
            kr: attitude-error gains (3,) [1/s^2] (angular accel per unit SO(3) error).
            kw: body-rate gains (3,) [1/s].
            i_limit: symmetric per-axis integrator clamp [m.s] (anti-windup).
            i_band: integrate the position error only within this radius [m] of the
                setpoint (held at zero farther out) -- anti-windup for a long transit.
            tilt_max: max commanded tilt [rad] (~0.52 = 30 deg). Caps the horizontal
                force so a large position error can't demand an extreme tilt that
                overshoots + clamps the allocator -- big moves become accel-limited.
            tilt_limit: enable the tilt cap (default True). Turn OFF to track an
                aggressive trajectory whose feed-forward already needs a large tilt.
        """
        # Force-at-links control allocation: [Fz, tau_x, tau_y] -> per-rotor thrust. The
        # rotor +z forces give collective + r x F roll/pitch (the vehicle applies them
        # the rotor links); yaw is a separate body couple, so no kappa enters here.
        rx = torch.as_tensor(rotor_x, dtype=torch.float32)
        ry = torch.as_tensor(rotor_y, dtype=torch.float32)
        mix3 = torch.stack([torch.ones_like(rx), ry, -rx])  # (3, n_rotors)
        self._mix3_inv = torch.linalg.pinv(mix3)  # (n_rotors, 3)
        self._mass = torch.as_tensor(mass, dtype=torch.float32)
        self._inertia = torch.as_tensor(inertia, dtype=torch.float32)
        self.dt = float(dt)
        self.gravity = float(gravity)
        self.i_limit = float(i_limit)
        self.i_band = float(i_band)
        self._tilt_max = float(tilt_max)
        self._tilt_limit = bool(tilt_limit)
        self._sp_pos = torch.tensor(position, dtype=torch.float32)
        self._sp_vel = torch.zeros(3)  # velocity feed-forward (0 = hold; set to track)
        self._sp_acc = torch.zeros(3)  # acceleration feed-forward (0 = hold)
        self._sp_body_rate = torch.zeros(3)  # body-rate feed-forward (0 = hold)
        self._sp_yaw = float(yaw)
        # Gains: (3,) shared across the batch, or (N, 3) per-env (a gain sweep). The
        # loop math (`self.kp * e_pos` etc.) broadcasts against the (N, 3) errors.
        self.kp = torch.as_tensor(kp, dtype=torch.float32)
        self.kv = torch.as_tensor(kv, dtype=torch.float32)
        self.ki = torch.as_tensor(ki, dtype=torch.float32)
        self.kr = torch.as_tensor(kr, dtype=torch.float32)
        self.kw = torch.as_tensor(kw, dtype=torch.float32)
        self._state: State | None = None
        self._i: torch.Tensor | None = None  # position-error integral, lazily sized

    def to(self, device: torch.device | str) -> PDController:
        """Move gains / setpoint / mass / inertia / integrator to `device`."""
        self._mass = self._mass.to(device)
        self._inertia = self._inertia.to(device)
        self._mix3_inv = self._mix3_inv.to(device)
        self._sp_pos = self._sp_pos.to(device)
        self._sp_vel = self._sp_vel.to(device)
        self._sp_acc = self._sp_acc.to(device)
        self._sp_body_rate = self._sp_body_rate.to(device)
        for name in ("kp", "kv", "ki", "kr", "kw"):
            setattr(self, name, getattr(self, name).to(device))
        if self._i is not None:
            self._i = self._i.to(device)
        return self

    # ------------------------------------------------------------------ Backend hooks
    def update_state(self, state: State) -> None:
        """Latch the State; lazily allocate the integrator to (num_envs, 3)."""
        self._state = state
        if self._i is None or self._i.shape[0] != state.position.shape[0]:
            self._i = torch.zeros_like(state.position)

    def actuation(self) -> Actuation:
        """Run one geometric control step; return the per-rotor-thrust `Actuation`."""
        s = self._state
        if s is None or self._i is None:
            raise RuntimeError("update_state() must be called before actuation()")
        dev = s.position.device
        rot = so3.quat_to_matrix(s.attitude)  # body (FLU) -> world (ENU); cols = axes

        # ---- Loop 1: position/velocity (+ integral) -> thrust + desired attitude ----
        e_pos = self._sp_pos - s.position
        e_vel = self._sp_vel - s.linear_velocity  # velocity feed-forward (0 = hold)
        # Anti-windup: integrate the position error only WITHIN `i_band` of the setpoint
        # (zero farther out). Unconditional integration saturated each transit -> the
        # error grew leg-over-leg and the horizontal loop diverged.
        near = (e_pos.norm(dim=-1, keepdim=True) < self.i_band).to(e_pos.dtype)
        self._i = near * (self._i + e_pos * self.dt).clamp(-self.i_limit, self.i_limit)
        f_des = self.kp * e_pos + self.kv * e_vel + self.ki * self._i + self._sp_acc
        f_des[..., 2] += self.gravity  # gravity feed-forward (ENU up)
        force_des = self._mass[..., None] * f_des  # (n, 3)
        if self._tilt_limit:
            # Tilt limit: cap the horizontal force so tilt stays <= tilt_max. A large
            # position error otherwise demands an extreme tilt (1.4 m -> ~41 deg) that
            # overshoots + clamps the allocator, diverging the horizontal loop. OFF for
            # aggressive tracking whose feed-forward already needs a big tilt.
            f_xy = force_des[..., :2]
            f_xy_max = force_des[..., 2:3].clamp(min=1e-3) * math.tan(self._tilt_max)
            fn = f_xy.norm(dim=-1, keepdim=True).clamp(min=1e-6)
            scale = (f_xy_max / fn).clamp(max=1.0)
            force_des = torch.cat([f_xy * scale, force_des[..., 2:3]], dim=-1)

        b3 = rot[..., 2]  # body-up in world
        thrust = (force_des * b3).sum(dim=-1)  # project onto body-up

        norm = force_des.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        b3_des = force_des / norm
        yaw = torch.tensor(self._sp_yaw, device=dev)
        c1 = torch.stack([yaw.cos(), yaw.sin(), torch.zeros((), device=dev)])
        b2_des = torch.cross(b3_des, c1.expand_as(b3_des), dim=-1)
        b2_des /= b2_des.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        b1_des = torch.cross(b2_des, b3_des, dim=-1)
        rot_des = torch.stack([b1_des, b2_des, b3_des], dim=-1)  # (n, 3, 3)

        # ---- Loop 2: SO(3) attitude error -> angular accel -> torque via inertia ----
        err = rot_des.mT @ rot - rot.mT @ rot_des
        e_rot = 0.5 * so3.vee(err)
        e_omega = s.angular_velocity - self._sp_body_rate
        ang_acc = -self.kr * e_rot - self.kw * e_omega
        jw = self._inertia * s.angular_velocity
        torque = self._inertia * ang_acc + torch.cross(s.angular_velocity, jw, dim=-1)

        # Allocate [Fz, tau_x, tau_y] -> per-rotor thrust (applied force-at-links); the
        # yaw is a pure body couple (a +z rotor force makes no yaw).
        w = torch.stack([thrust, torque[..., 0], torque[..., 1]], dim=-1)
        rotor_thrust = (w @ self._mix3_inv.T).clamp(min=0.0)
        body_torque = torch.zeros_like(torque)
        body_torque[..., 2] = torque[..., 2]
        return Actuation(rotor_thrust=rotor_thrust, body_torque=body_torque)

    def reset(self, env_ids: Any = None) -> None:
        """Clear the position-error integrator for the given envs."""
        if self._i is None:
            return
        if env_ids is None:
            self._i.zero_()
        else:
            self._i[env_ids] = 0.0

    # ------------------------------------------------------------------ setpoint API
    def set_reference(
        self,
        position: torch.Tensor | tuple[float, float, float],
        velocity: torch.Tensor | tuple[float, float, float] | None = None,
        acceleration: torch.Tensor | tuple[float, float, float] | None = None,
        body_rate: torch.Tensor | tuple[float, float, float] | None = None,
        yaw: float | None = None,
    ) -> None:
        """Set the full tracking reference: position + feed-forward terms + yaw.

        The per-step trajectory feed (what `classical_nav`/`classical_sweep` call each
        control step). Each vector is (3,) shared or (num_envs, 3) per-env. An omitted
        `velocity`/`acceleration` resets that feed-forward to zero (hold semantics --
        no stale feed-forward outlives its trajectory); an omitted `yaw` keeps the
        current yaw setpoint.
        """
        dev = self._sp_pos.device
        self._sp_pos = torch.as_tensor(position, dtype=torch.float32, device=dev)
        self._sp_vel = (
            torch.zeros(3, device=dev)
            if velocity is None
            else torch.as_tensor(velocity, dtype=torch.float32, device=dev)
        )
        self._sp_acc = (
            torch.zeros(3, device=dev)
            if acceleration is None
            else torch.as_tensor(acceleration, dtype=torch.float32, device=dev)
        )
        self._sp_body_rate = (
            torch.zeros(3, device=dev)
            if body_rate is None
            else torch.as_tensor(body_rate, dtype=torch.float32, device=dev)
        )
        if yaw is not None:
            self._sp_yaw = float(yaw)

    def set_position(self, position: tuple[float, float, float]) -> None:
        """Set the ENU position setpoint [m]."""
        self._sp_pos = torch.tensor(
            position, dtype=torch.float32, device=self._sp_pos.device
        )

    def nudge_position(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0) -> None:
        """Shift the ENU position setpoint by (dx, dy, dz) metres."""
        self._sp_pos += torch.tensor(
            [dx, dy, dz], dtype=torch.float32, device=self._sp_pos.device
        )

    def nudge_yaw(self, dyaw: float) -> None:
        """Shift the yaw setpoint by dyaw radians."""
        self._sp_yaw += float(dyaw)
