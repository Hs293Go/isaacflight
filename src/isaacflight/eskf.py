"""Basic error-state Kalman filter (ESKF): IMU prediction + position correction.

A torch-native, single-instance port of the eskf-baseline
(`~/lidar_ws/src/eskf-baseline`): an 18-D error state `[dp, dtheta, dv, dba, dbg, dg]`
over a nominal `(p, q, v, accel_bias, gyro_bias, gravity)`. `predict` propagates from
the IMU (body specific force + body rate -- exactly the `Imu` sensor's output);
`update_position` corrects from a `LocalPosition` ENU fix. The rotation primitives
reuse `so3` (xyzw quaternions, active body->world), matching the kernel convention;
the baseline's hand-rolled quat helpers are NOT duplicated.

The single-vehicle / SITL shape (what `pd_hover` flies on): the autopilot estimates
`State` from noisy sensors instead of reading ground truth. With IMU + position only,
yaw is unobservable (no heading reference) -- fine for hover, which never commands yaw.
A batched filter for the vectorized runner is future work; the baseline is single-env.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from isaacflight import so3
from isaacflight.state import State

_TANGENT = 18  # error state: [dp(3), dtheta(3), dv(3), dba(3), dbg(3), dg(3)]


@dataclass
class EskfConfig:
    """IMU process-noise densities, position measurement noise, and initial covariance.

    Process-noise defaults trace to the eskf-baseline `Config`; `position_meas_std`
    matches the `LocalPosition` sensor (autopilot `reported_pos_std_dev`).
    """

    # Filter tuning (NOT the true sensor noise): accel/gyro densities are set high so
    # the filter trusts the frequent GPS and stays adaptive; the bias random walks stay
    # small so a maneuver's acceleration is explained as velocity, not as a (mis-)bias.
    accel_noise_density: float = 0.5
    gyro_noise_density: float = 0.05
    accel_bias_random_walk: float = 0.001
    gyro_bias_random_walk: float = 0.0001
    position_meas_std: float = 0.5  # GPS std [m]
    init_pos_std: float = 0.5
    init_att_std: float = 0.2  # rad
    init_vel_std: float = 1.0
    init_accel_bias_std: float = 0.1
    init_gyro_bias_std: float = 0.01
    # Gravity is NOT estimated: from IMU + position only, a gravity error is
    # indistinguishable from a sustained acceleration (unobservable in accelerated
    # flight), and estimating it destabilizes the vertical channel. std 0 + no gravity
    # process noise keeps the gravity block of P at zero, so it is never mis-corrected.
    init_grav_std: float = 0.0


class Eskf:
    """Single-vehicle ESKF over IMU prediction + ENU position correction.

    Nominal state: position `p` (ENU), orientation `q` (xyzw, FLU->ENU), velocity `v`
    (ENU), `accel_bias` / `gyro_bias` (body), and the ENU `gravity` vector. The 18x18
    error covariance `P` is propagated with the baseline's analytic Jacobians.
    """

    def __init__(
        self,
        *,
        position: torch.Tensor,
        attitude: torch.Tensor,
        device: torch.device | str,
        config: EskfConfig | None = None,
        gravity: float = 9.81,
    ):
        """Init the nominal state from a reference pose; set the covariance."""
        self.cfg = config or EskfConfig()
        dev = torch.device(device)
        self._dev = dev
        self.p = position.detach().to(dev).reshape(3).clone()
        self.q = attitude.detach().to(dev).reshape(4).clone()
        self.v = torch.zeros(3, device=dev)
        self.accel_bias = torch.zeros(3, device=dev)
        self.gyro_bias = torch.zeros(3, device=dev)
        self.gravity = torch.tensor([0.0, 0.0, -gravity], device=dev)  # ENU points down
        self._last_gyro = torch.zeros(3, device=dev)
        c = self.cfg
        init_var = torch.tensor(
            [c.init_pos_std] * 3
            + [c.init_att_std] * 3
            + [c.init_vel_std] * 3
            + [c.init_accel_bias_std] * 3
            + [c.init_gyro_bias_std] * 3
            + [c.init_grav_std] * 3,
            device=dev,
        ).square()
        self.P = torch.diag(init_var)

    # --------------------------------------------------------------------- prediction
    def predict(self, accel: torch.Tensor, gyro: torch.Tensor, dt: float) -> None:
        """Strapdown propagate the nominal state and the error covariance by `dt`.

        Args:
            accel: (3,) body-frame specific force [m/s^2] (the `Imu` accel).
            gyro: (3,) body-frame angular rate [rad/s] (the `Imu` gyro).
            dt: timestep [s].
        """
        accel = accel.reshape(3)
        gyro = gyro.reshape(3)
        accel_ub = accel - self.accel_bias
        gyro_ub = gyro - self.gyro_bias
        d_theta = gyro_ub * dt
        r = so3.quat_to_matrix(self.q)  # body -> world
        accel_world = r @ accel_ub + self.gravity

        # nominal motion (Euler; first-order quaternion update)
        self.p += self.v * dt
        self.q = so3.quat_multiply(self.q, so3.angle_axis_to_quat(d_theta))
        self.q /= self.q.norm().clamp_min(1e-12)
        self.v += accel_world * dt
        self._last_gyro = gyro

        # error-state transition F and process noise Q (baseline motion_jacobians)
        eye3 = torch.eye(3, device=self._dev)
        f = torch.zeros((_TANGENT, _TANGENT), device=self._dev)
        f[0:3, 0:3] = eye3
        f[0:3, 6:9] = dt * eye3
        f[3:6, 3:6] = so3.angle_axis_to_matrix(-d_theta)
        f[3:6, 12:15] = -dt * eye3
        f[6:9, 3:6] = -dt * (r @ so3.hat(accel_ub))  # d(vel)/d(theta)
        f[6:9, 6:9] = eye3
        f[6:9, 9:12] = -dt * r
        f[6:9, 15:18] = dt * eye3
        f[9:12, 9:12] = eye3
        f[12:15, 12:15] = eye3
        f[15:18, 15:18] = eye3

        # Discrete process noise from continuous densities: variance = density^2 * dt
        # (NOT (density*dt)^2 -- that extra dt makes Q ~100x too small at dt=1e-2,
        # so the filter goes overconfident, ignores the GPS, and rides its own drift).
        c = self.cfg
        q = torch.zeros((_TANGENT, _TANGENT), device=self._dev)
        q[3:6, 3:6] = (c.gyro_noise_density**2 * dt) * eye3
        q[6:9, 6:9] = (c.accel_noise_density**2 * dt) * eye3
        q[9:12, 9:12] = (c.accel_bias_random_walk**2 * dt) * eye3
        q[12:15, 12:15] = (c.gyro_bias_random_walk**2 * dt) * eye3

        self.P = f @ self.P @ f.mT + q

    # --------------------------------------------------------------------- correction
    def update_position(self, position: torch.Tensor) -> None:
        """Correct with an ENU position fix (the `LocalPosition` sensor)."""
        position = position.reshape(3)
        h = torch.zeros((3, _TANGENT), device=self._dev)
        h[0:3, 0:3] = torch.eye(3, device=self._dev)
        r_meas = (self.cfg.position_meas_std**2) * torch.eye(3, device=self._dev)

        innovation = position - self.p  # (3,)
        s = h @ self.P @ h.mT + r_meas
        gain = self.P @ h.mT @ torch.linalg.inv(s)  # (18, 3)
        dx = gain @ innovation  # (18,)
        self._inject(dx)
        ident = torch.eye(_TANGENT, device=self._dev)
        self.P = (ident - gain @ h) @ self.P
        self.P = 0.5 * (self.P + self.P.mT)  # keep symmetric

    def _inject(self, dx: torch.Tensor) -> None:
        """Fold the error-state correction into the nominal state (boxplus)."""
        dp, d_theta, dv, dba, dbg, dg = torch.split(dx, 3)
        self.p += dp
        self.q = so3.quat_multiply(self.q, so3.angle_axis_to_quat(d_theta))
        self.q /= self.q.norm().clamp_min(1e-12)
        self.v += dv
        self.accel_bias += dba
        self.gyro_bias += dbg
        self.gravity += dg

    # ------------------------------------------------------------------------- output
    def state(self) -> State:
        """The estimated `State` (batched n=1); the controller's stand-in for truth."""
        rate = self._last_gyro - self.gyro_bias
        return State(
            position=self.p.clone()[None],
            attitude=self.q.clone()[None],
            linear_velocity=self.v.clone()[None],
            angular_velocity=rate[None],
            linear_acceleration=torch.zeros(1, 3, device=self._dev),
        )
