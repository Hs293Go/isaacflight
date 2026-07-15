"""Geometric position/attitude control: a pure `PIDController` + a `Backend` adapter.

Two pieces, split along the framework boundary:

  - `PIDController` -- the MATH. A torch-native, batch-native two-loop geometric
    controller (Lee et al. SE(3)) built on `so3`. `compute(state, setpoint, inertial,
    allocation)` is a pure function of its inputs (plus the position-error integral it
    carries): the airframe FACTS arrive as arguments -- `InertialProperties`
    (mass/inertia, live from the articulation) and the geometry's `allocation` (the
    `[Fz, tau_x, tau_y] -> per-rotor` map) -- so one controller is airframe-agnostic.
  - `ClassicalControllerBackend` -- the `Backend` ADAPTER. Holds the tracking setpoint
    and the airframe facts, keeps the setpoint API (`set_reference`/`nudge_*`) and the
    Backend lifecycle (`update_state`/`actuation`/`reset`), and delegates the math to a
    `PIDController`.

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

from dataclasses import dataclass, field
import math
from typing import TYPE_CHECKING, Any

import torch

from isaacflight import so3
from isaacflight.actuation import Actuation
from isaacflight.backends import Backend
from isaacflight.quadrotor import mixer_allocation

if TYPE_CHECKING:
    from isaacflight.state import State


@dataclass
class PIDControllerCfg:
    """Control POLICY for the geometric PID controller (gains + loop constants).

    The tunables and the world/actuation constants the loops need -- NOT airframe
    facts. Mass, inertia, and the rotor allocation are the craft's (live from the
    articulation / its geometry) and arrive at `PIDController.compute` as
    `InertialProperties` + `allocation`, never baked in here.
    """

    kp: tuple[float, float, float] = (6.0, 6.0, 8.0)  # position-error gains, ENU
    kv: tuple[float, float, float] = (4.0, 4.0, 8.0)  # velocity-error gains, ENU
    ki: tuple[float, float, float] = (0.8, 0.8, 1.0)  # integral gains, ENU
    kr: tuple[float, float, float] = (120.0, 120.0, 40.0)  # attitude gains [1/s^2]
    kw: tuple[float, float, float] = (16.0, 16.0, 8.0)  # body-rate gains [1/s]
    i_limit: float = 1.0  # symmetric per-axis integrator clamp [m.s] (anti-windup)
    i_band: float = 0.3  # integrate the position error only within this radius [m]
    dt: float = 0.01  # control period [s] (physics step), integrates the position error
    gravity: float = 9.81  # gravitational acceleration [m/s^2]
    tilt_max: float = 0.52  # max commanded tilt [rad] (~30 deg) when the cap is on
    tilt_limit: bool = True  # cap the horizontal force so tilt stays <= tilt_max


@dataclass
class InertialProperties:
    """Live, batch-aware rigid-body properties read from the articulation.

    Mass / inertia are the Articulation's (read live from the USD), never baked into
    the airframe spec -- so a slung-payload delta or a per-env inertia
    domain-randomization just changes these tensors. Batch shapes: `mass` () or (N,);
    `inertia` (3,) or (N, 3), principal [Ixx, Iyy, Izz] kg.m^2.
    """

    mass: torch.Tensor
    inertia: torch.Tensor

    def to(self, device: torch.device | str) -> InertialProperties:
        """Move mass / inertia to `device`; returns self."""
        self.mass = self.mass.to(device)
        self.inertia = self.inertia.to(device)
        return self


@dataclass
class QuadrotorControlSetpoint:
    """Tracking reference: position + feed-forward (vel / acc / body-rate) + yaw.

    Each vector is (3,) shared or (num_envs, 3) per-env; an unset feed-forward defaults
    to zero (hold semantics). `yaw` is the ENU heading setpoint [rad].
    """

    position: torch.Tensor
    velocity: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    acceleration: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    body_rate: torch.Tensor = field(default_factory=lambda: torch.zeros(3))
    yaw: float = 0.0


class PIDController:
    """Pure two-loop geometric position/attitude controller; no Backend, no I/O."""

    def __init__(self, cfg: PIDControllerCfg | None = None):
        """Build from a `PIDControllerCfg`; the integrator is sized lazily."""
        cfg = PIDControllerCfg() if cfg is None else cfg
        # Gains: (3,) shared across the batch, or (N, 3) per-env (a gain sweep). The
        # loop math (`self.kp * e_pos` etc.) broadcasts against the (N, 3) errors.
        self.kp = torch.as_tensor(cfg.kp, dtype=torch.float32)
        self.kv = torch.as_tensor(cfg.kv, dtype=torch.float32)
        self.ki = torch.as_tensor(cfg.ki, dtype=torch.float32)
        self.kr = torch.as_tensor(cfg.kr, dtype=torch.float32)
        self.kw = torch.as_tensor(cfg.kw, dtype=torch.float32)
        self.i_limit = float(cfg.i_limit)
        self.i_band = float(cfg.i_band)
        self.dt = float(cfg.dt)
        self.gravity = float(cfg.gravity)
        self._tilt_max = float(cfg.tilt_max)
        self._tilt_limit = bool(cfg.tilt_limit)
        self._i: torch.Tensor | None = None  # position-error integral, lazily sized

    def to(self, device: torch.device | str) -> PIDController:
        """Move the gains (and the integrator, if built) to `device`; returns self."""
        for name in ("kp", "kv", "ki", "kr", "kw"):
            setattr(self, name, getattr(self, name).to(device))
        if self._i is not None:
            self._i = self._i.to(device)
        return self

    def reset(self, env_ids: Any = None) -> None:
        """Clear the position-error integrator for the given envs (all if None)."""
        if self._i is None:
            return
        if env_ids is None:
            self._i.zero_()
        else:
            self._i[env_ids] = 0.0

    def compute(
        self,
        state: State,
        setpoint: QuadrotorControlSetpoint,
        inertial: InertialProperties,
        allocation: torch.Tensor,
    ) -> Actuation:
        """Run one geometric control step; return the per-rotor-thrust `Actuation`.

        Args:
            state: current batched `State` (ENU world pos/vel, FLU attitude/body-rate).
            setpoint: the tracking reference + feed-forward terms.
            inertial: live mass / inertia (batch-aware); the gravity feed-forward and
                the angular-accel -> torque map.
            allocation: (n_rotors, 3) [Fz, tau_x, tau_y] -> per-rotor thrust map -- the
                pseudo-inverse of the airframe mixer (`Quadrotor.allocation`).
        """
        s = state
        sp = setpoint
        dev = s.position.device
        # Lazily size the integrator to (num_envs, 3) on first use / a batch change.
        if self._i is None or self._i.shape[0] != s.position.shape[0]:
            self._i = torch.zeros_like(s.position)
        rot = so3.quat_to_matrix(s.attitude)  # body (FLU) -> world (ENU); cols = axes

        # ---- Loop 1: position/velocity (+ integral) -> thrust + desired attitude ----
        e_pos = sp.position - s.position
        e_vel = sp.velocity - s.linear_velocity  # velocity feed-forward (0 = hold)
        # Anti-windup: integrate the position error only WITHIN `i_band` of the setpoint
        # (zero farther out). Unconditional integration saturated each transit -> the
        # error grew leg-over-leg and the horizontal loop diverged.
        near = (e_pos.norm(dim=-1, keepdim=True) < self.i_band).to(e_pos.dtype)
        self._i = near * (self._i + e_pos * self.dt).clamp(-self.i_limit, self.i_limit)
        f_des = self.kp * e_pos + self.kv * e_vel + self.ki * self._i + sp.acceleration
        f_des[..., 2] += self.gravity  # gravity feed-forward (ENU up)
        force_des = inertial.mass[..., None] * f_des  # (n, 3)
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
        yaw = torch.tensor(sp.yaw, device=dev)
        c1 = torch.stack([yaw.cos(), yaw.sin(), torch.zeros((), device=dev)])
        b2_des = torch.cross(b3_des, c1.expand_as(b3_des), dim=-1)
        b2_des /= b2_des.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        b1_des = torch.cross(b2_des, b3_des, dim=-1)
        rot_des = torch.stack([b1_des, b2_des, b3_des], dim=-1)  # (n, 3, 3)

        # ---- Loop 2: SO(3) attitude error -> angular accel -> torque via inertia ----
        err = rot_des.mT @ rot - rot.mT @ rot_des
        e_rot = 0.5 * so3.vee(err)
        e_omega = s.angular_velocity - sp.body_rate
        ang_acc = -self.kr * e_rot - self.kw * e_omega
        jw = inertial.inertia * s.angular_velocity
        torque = inertial.inertia * ang_acc + torch.cross(
            s.angular_velocity, jw, dim=-1
        )

        # Allocate [Fz, tau_x, tau_y] -> per-rotor thrust (applied force-at-links); the
        # yaw is a pure body couple (a +z rotor force makes no yaw).
        w = torch.stack([thrust, torque[..., 0], torque[..., 1]], dim=-1)
        rotor_thrust = (w @ allocation.mT).clamp(min=0.0)
        body_torque = torch.zeros_like(torque)
        body_torque[..., 2] = torque[..., 2]
        return Actuation(rotor_thrust=rotor_thrust, body_torque=body_torque)


class ClassicalControllerBackend(Backend):
    """`Backend` adapter over a pure `PIDController`: setpoint + live airframe facts."""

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
                allocation [Fz, tau_x, tau_y] -> per-rotor thrust (via
                `mixer_allocation`, the SAME builder the airframe `Quadrotor` uses).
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
        # Control POLICY -> the pure controller; airframe FACTS (geometry allocation +
        # live mass/inertia) stay separate so one controller is airframe-agnostic.
        cfg = PIDControllerCfg(
            kp=kp,
            kv=kv,
            ki=ki,
            kr=kr,
            kw=kw,
            i_limit=i_limit,
            i_band=i_band,
            dt=dt,
            gravity=gravity,
            tilt_max=tilt_max,
            tilt_limit=tilt_limit,
        )
        self._pid = PIDController(cfg)
        # Force-at-links control allocation: [Fz, tau_x, tau_y] -> per-rotor thrust,
        # built from the geometry (yaw is a separate body couple, so no kappa here).
        self._alloc = mixer_allocation(rotor_x, rotor_y)  # (n_rotors, 3)
        self._inertial = InertialProperties(
            torch.as_tensor(mass, dtype=torch.float32),
            torch.as_tensor(inertia, dtype=torch.float32),
        )
        self._sp_pos = torch.tensor(position, dtype=torch.float32)
        self._sp_vel = torch.zeros(3)  # velocity feed-forward (0 = hold; set to track)
        self._sp_acc = torch.zeros(3)  # acceleration feed-forward (0 = hold)
        self._sp_body_rate = torch.zeros(3)  # body-rate feed-forward (0 = hold)
        self._sp_yaw = float(yaw)
        self._state: State | None = None

    def to(self, device: torch.device | str) -> ClassicalControllerBackend:
        """Move the controller, airframe facts, and setpoint to `device`."""
        self._pid.to(device)
        self._inertial.to(device)
        self._alloc = self._alloc.to(device)
        self._sp_pos = self._sp_pos.to(device)
        self._sp_vel = self._sp_vel.to(device)
        self._sp_acc = self._sp_acc.to(device)
        self._sp_body_rate = self._sp_body_rate.to(device)
        return self

    # ------------------------------------------------------------------ Backend hooks
    def update_state(self, state: State) -> None:
        """Latch the State for the next `actuation()`."""
        self._state = state

    def actuation(self) -> Actuation:
        """Assemble the setpoint and delegate one step to the `PIDController`."""
        s = self._state
        if s is None:
            raise RuntimeError("update_state() must be called before actuation()")
        sp = QuadrotorControlSetpoint(
            position=self._sp_pos,
            velocity=self._sp_vel,
            acceleration=self._sp_acc,
            body_rate=self._sp_body_rate,
            yaw=self._sp_yaw,
        )
        return self._pid.compute(s, sp, self._inertial, self._alloc)

    def reset(self, env_ids: Any = None) -> None:
        """Clear the position-error integrator for the given envs."""
        self._pid.reset(env_ids)

    # ------------------------------------------------------------------ setpoint API
    def set_reference(
        self,
        position: torch.Tensor | tuple[float, float, float],
        velocity: torch.Tensor | tuple[float, float, float] | None = None,
        acceleration: torch.Tensor | tuple[float, float, float] | None = None,
        body_rate: torch.Tensor | tuple[float, float, float] | None = None,
        yaw: torch.Tensor | float | None = None,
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
