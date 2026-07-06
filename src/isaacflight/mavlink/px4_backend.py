"""Px4Backend: fly a kernel Vehicle from a real PX4 autopilot over MAVLink HIL.

Implements the kernel `Backend` for the single-vehicle SITL path. Each step it takes the
latest `State` + IMU / local-position measurements, runs ONE timeout-aware lockstep
`exchange` (send HIL_SENSOR/HIL_GPS, block-with-deadline for HIL_ACTUATOR_CONTROLS), and
emits an `Actuation` with the per-rotor command PX4 chose.

Unlike Pegasus it does NOT reimplement a thrust curve (no input_offset/scaling/
zero_position): it remaps PX4's normalized motor outputs to the airframe's `[-1, 1]`
action and emits `Actuation(rotor=...)`; the runner's shared `Quadrotor.step` turns that
into the body wrench -- SITL and RL ride one motor model. Frame work is the `State`
NED-FRD accessors + `conversions` (our IMU/State are ENU-FLU; PX4 HIL is NED-FRD).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from isaacflight import conversions, so3
from isaacflight.actuation import Actuation
from isaacflight.backends import Backend
from isaacflight.mavlink import geo_mag
from isaacflight.sensors import Barometer, BarometerNoiseConfig

if TYPE_CHECKING:
    from isaacflight.mavlink.hil import GeodeticHome, HilCodec
    from isaacflight.mavlink.lockstep import LockstepSession
    from isaacflight.sensors import ImuMeasurement, LocalPositionMeasurement
    from isaacflight.state import State


class Px4Backend(Backend):
    """Kernel `Backend` driving a vehicle from PX4 over HIL lockstep (single env)."""

    def __init__(
        self,
        session: LockstepSession,
        codec: HilCodec,
        *,
        home: GeodeticHome,
        n_rotors: int = 4,
        motor_order: tuple[int, ...] | None = None,
        dt: float = 0.004,
        device: str = "cpu",
        baro_noise: float = 0.005,
        mag_noise: float = 0.001,
        realtime: bool = False,
    ):
        """Wire the backend to a lockstep session.

        Args:
            session: the `LockstepSession` (over a real or loopback transport).
            codec: the `HilCodec` (shared with the session).
            home: geodetic origin mapping local ENU -> lat/lon for HIL_GPS.
            n_rotors: rotors to read from PX4's actuator outputs.
            motor_order: PX4 motor index -> airframe rotor index permutation (identity
                if None). PX4's layout differs from our SourceOne/betaflight geometry;
                pin this in the live smoke.
            dt: HIL message timestep [s] (advances the PX4 sim clock).
            device: device for the emitted action (match the airframe/vehicle).
            baro_noise: std [hPa] of barometer noise -- PX4 flags a perfectly constant
                pressure as STALE and refuses to arm, so dither it like a real sensor.
            mag_noise: std [gauss] of magnetometer noise -- same STUCK trap as the baro
                (a held craft's field is constant, so PX4 freezes it; yaw never aligns).
            realtime: if True, use the non-blocking `session.poll` (PX4 real-time, no
                lockstep) instead of the blocking `exchange` -- the passive-harness path
                where an EXTERNAL controller (ROS2/DDS) flies PX4; the last-known motor
                command is reused between updates. Default False = lockstep `exchange`.
        """
        self._session = session
        self._realtime = realtime
        self._codec = codec
        self._home = home
        self._n = n_rotors
        self._order = motor_order or tuple(range(n_rotors))
        self._dt = dt
        self._device = device
        # The kernel Barometer owns the ISA model + MSL consistency (see its docstring)
        self._baro = Barometer(
            1,
            device,
            alt_ref_m=home.alt_m,
            noise=BarometerNoiseConfig(pressure_std=baro_noise),
        )
        self._mag_noise = mag_noise
        # WMM Earth field at home, world-ENU. EKF2 only fuses the mag (-> aligns yaw ->
        # lets the craft arm) if the measured strength + inclination match its internal
        # WMM (Ekf::checkMagField), so build it from the same model, not a guess.
        bn, be, bd = geo_mag.field_ned_gauss(home.lat_deg, home.lon_deg)
        self._field_enu = (be, bn, -bd)  # NED -> ENU
        self._state: State | None = None
        self._imu: ImuMeasurement | None = None
        self._gps: LocalPositionMeasurement | None = None
        self._utime = 0
        self._last_controls: list[float] | None = None

    @property
    def last_controls(self) -> list[float] | None:
        """PX4's raw normalized motor outputs from the last exchange (for debugging)."""
        return self._last_controls

    def wait_ready(self, timeout: float = 10.0) -> bool:
        """Block (up to `timeout`) for PX4's first heartbeat before lockstepping."""
        return self._session.wait_heartbeat(timeout)

    def update_state(self, state: State) -> None:
        """Latch the latest batched `State` (single env: row 0 is used for HIL)."""
        self._state = state

    def update_sensor(self, sensor_type: str, data: Any) -> None:
        """Latch an IMU or local-position measurement (other sensors ignored)."""
        if sensor_type == "imu":
            self._imu = data
        elif sensor_type in {"gps", "local_position"}:
            self._gps = data

    def actuation(self) -> Actuation:
        """Run one lockstep exchange; map PX4's outputs to a per-rotor `Actuation`.

        Returns the airframe `[-1, 1]` action (the runner's `Quadrotor.step` makes the
        wrench). Raises `LockstepTimeoutError` (via the session) if PX4 does not reply.
        """
        if self._state is None or self._imu is None:
            raise RuntimeError("need a State and an IMU update before actuation()")
        self._utime += int(self._dt * 1e6)

        # IMU: our measurement is body-FLU; PX4 HIL wants body-FRD.
        accel_frd = conversions.vec_flu_frd(self._imu.accel[0]).tolist()
        gyro_frd = conversions.vec_flu_frd(self._imu.gyro[0]).tolist()

        # Mag + baro -- EKF2 needs them to converge (heading + height).
        # Mag: rotate the world-ENU field into the body, then FLU->FRD (like the IMU).
        # Dither it -- a held craft's field is perfectly constant, which PX4's data
        # validator flags as STUCK; vehicle_magnetometer then freezes, mag fusion never
        # starts, yaw never aligns, and it never arms (same trap as the baro).
        att = self._state.attitude[0]
        field = torch.tensor(self._field_enu, dtype=att.dtype, device=att.device)
        mag_flu = so3.quat_rotate(so3.quat_conjugate(att[None]), field[None])[0]
        mag = conversions.vec_flu_frd(mag_flu)
        mag_frd = (mag + torch.randn_like(mag) * self._mag_noise).tolist()
        # Baro: the kernel Barometer reports MSL (home alt + local up) so it AGREES
        # with HIL_GPS, ISA pressure + dither (both lessons live in its docstrings).
        bm = self._baro.update(self._state, self._dt)
        baro = (float(bm.pressure_hpa[0]), float(bm.altitude_m[0]), bm.temperature_c)

        # HIL_GPS only on a FRESH fix (consume it): real GPS is ~10 Hz, and sending it
        # every 250 Hz step over-weights EKF2's position fusion -> a noisy velocity
        # estimate ("vertical velocity unstable") + intermittent estimate glitches.
        gps = None
        if self._gps is not None:
            east, north, up = self._gps.position[0].tolist()
            lat, lon, alt = self._home.enu_to_geodetic(east, north, up)
            vel_ned = conversions.vec_enu_ned(self._state.linear_velocity[0]).tolist()
            gps = (lat, lon, alt, vel_ned)
            self._gps = None  # consume: rate = the GPS sensor's update_rate, not 250 Hz

        if self._realtime:
            # Passive harness: PX4 runs real-time under an external (DDS) controller.
            # Non-blocking -- reuse the last-known command between PX4 updates.
            controls = self._session.poll(
                self._utime, accel_frd, gyro_frd, mag_frd=mag_frd, baro=baro, gps=gps
            )
            if controls is None:
                controls = self._last_controls  # None only during warmup
        else:
            controls = self._session.exchange(
                self._utime, accel_frd, gyro_frd, mag_frd=mag_frd, baro=baro, gps=gps
            )
        self._last_controls = controls
        # Idle only during warmup (no PX4 actuator message yet). PX4's SimulatorMavlink
        # memsets HIL_ACTUATOR_CONTROLS and fills the outputs ONLY when armed, so a
        # disarmed PX4 already streams all-zero controls -> _to_action maps 0 -> -1 ->
        # motors idle on their own; no arm gate needed (and the HIL `mode` arm bit is an
        # unreliable signal that once stranded the craft while PX4 flew -- no takeoff).
        if controls is None:
            return Actuation(rotor=torch.full((1, self._n), -1.0, device=self._device))
        return Actuation(rotor=self._to_action(controls))

    def _to_action(self, controls: list[float]) -> torch.Tensor:
        """PX4 normalized motor outputs [0, 1] -> airframe action [-1, 1], reordered."""
        picked = [controls[i] for i in self._order]
        t = torch.tensor(picked, dtype=torch.float32, device=self._device)
        return (2.0 * t - 1.0).clamp(-1.0, 1.0)[None]  # (1, n_rotors)

    def reset(self, env_ids: Any = None) -> None:
        """No backend-internal episode state to reset (PX4 owns the controller)."""
        _ = env_ids
