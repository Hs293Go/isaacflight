"""Timeout-aware PX4 lockstep state machine over a `Transport` -- the hang fix.

Pegasus blocks the physics thread FOREVER on the actuator `recv` (no timeout); a slow or
dead PX4 deadlocks the whole sim. Here `exchange` carries a DEADLINE and raises
`LockstepTimeoutError` instead (per CLAUDE.md). The `LockstepRunner` quarantines this
so a SITL hang can never reach the vectorized trainer.

One `exchange` per sim step: send the sim sensors (HIL_SENSOR + optional HIL_GPS, with a
~1 Hz heartbeat), then block-with-deadline for the `HIL_ACTUATOR_CONTROLS` reply and
return its normalized motor outputs. The codec/transport split keeps this testable on a
loopback -- no socket, no autopilot.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING

from pymavlink import mavutil

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from isaacflight.mavlink.hil import HilCodec
    from isaacflight.mavlink.transport import Transport

_ARMED = mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED


class LockstepTimeoutError(RuntimeError):
    """PX4 returned no HIL_ACTUATOR_CONTROLS within the deadline (it may have hung)."""


class LockstepSession:
    """Drive the PX4 HIL lockstep handshake over a `Transport`, with a recv deadline."""

    def __init__(
        self,
        codec: HilCodec,
        transport: Transport,
        *,
        timeout: float = 2.0,
        poll: float = 0.002,
        clock: Callable[[], float] = time.monotonic,
    ):
        """Configure the session.

        Args:
            codec: the `HilCodec` that packs/parses MAVLink.
            transport: the channel to PX4 (real or loopback).
            timeout: max seconds to wait for the actuator reply before raising.
            poll: sleep between empty recv polls [s].
            clock: monotonic time source (injectable for tests).
        """
        self._codec = codec
        self._transport = transport
        self._timeout = timeout
        self._poll = poll
        self._clock = clock
        self._last_heartbeat = float("-inf")
        self._received_first = False
        self._armed = False

    @property
    def armed(self) -> bool:
        """Whether the last actuator message reported the vehicle armed."""
        return self._armed

    def wait_heartbeat(self, timeout: float = 10.0) -> bool:
        """Block (up to `timeout`) for PX4's first HEARTBEAT; True if received."""
        deadline = self._clock() + timeout
        while self._clock() < deadline:
            for msg in self._transport.recv(timeout=self._poll):
                if msg.get_type() == "HEARTBEAT":
                    return True
            time.sleep(self._poll)
        return False

    def exchange(
        self,
        time_usec: int,
        accel_frd: Sequence[float],
        gyro_frd: Sequence[float],
        *,
        mag_frd: Sequence[float] | None = None,
        baro: Sequence[float] | None = None,
        gps: tuple[float, float, float, Sequence[float]] | None = None,
    ) -> list[float] | None:
        """One lockstep step: send sim sensors, block-with-deadline for motor outputs.

        Args:
            time_usec: sim time stamp [us] (HIL message clock).
            accel_frd: body specific force [m/s^2] (NED-FRD).
            gyro_frd: body angular rate [rad/s] (NED-FRD).
            mag_frd: optional body magnetic field.
            baro: optional (abs_pressure[hPa], pressure_alt[m], temperature[C]).
            gps: optional (lat_deg, lon_deg, alt_m, vel_ned).

        Returns:
            The normalized motor outputs, or None during warmup (before PX4's first
            actuator -- the caller should idle the motors).

        Raises:
            LockstepTimeoutError: if no actuator reply arrives within `timeout`.
        """
        self._send_sensors(
            time_usec, accel_frd, gyro_frd, mag_frd=mag_frd, baro=baro, gps=gps
        )

        # Block for the reply, but only AFTER the first actuator. In warmup PX4 needs
        # several sensor samples to init its estimator before commanding; blocking on
        # step 0 deadlocks (PX4 waits for our next sensor, we for its). So until the
        # first actuator we poll once and return None (the runner idles the motors).
        deadline = self._clock() + self._timeout
        while True:
            for msg in self._transport.recv(timeout=self._poll):
                if msg.get_type() == "HIL_ACTUATOR_CONTROLS":
                    self._received_first = True
                    controls, mode = self._codec.actuator_controls(msg)
                    self._armed = bool(mode & _ARMED)
                    return controls
            if not self._received_first:
                return None  # warmup: PX4 not commanding yet -- do not block
            if self._clock() >= deadline:
                raise LockstepTimeoutError(
                    f"no HIL_ACTUATOR_CONTROLS within {self._timeout:.2f}s (PX4 hung?)"
                )
            time.sleep(self._poll)

    def _send_sensors(
        self,
        time_usec: int,
        accel_frd: Sequence[float],
        gyro_frd: Sequence[float],
        *,
        mag_frd: Sequence[float] | None = None,
        baro: Sequence[float] | None = None,
        gps: tuple[float, float, float, Sequence[float]] | None = None,
    ) -> None:
        """Send the ~1 Hz heartbeat + HIL_SENSOR (+ HIL_GPS) for this sim step."""
        now = self._clock()
        if now - self._last_heartbeat >= 1.0:
            self._transport.send(self._codec.heartbeat())
            self._last_heartbeat = now
        self._transport.send(
            self._codec.hil_sensor(
                time_usec, accel_frd, gyro_frd, mag_frd=mag_frd, baro=baro
            )
        )
        if gps is not None:
            lat, lon, alt, vel_ned = gps
            self._transport.send(self._codec.hil_gps(time_usec, lat, lon, alt, vel_ned))

    def poll(
        self,
        time_usec: int,
        accel_frd: Sequence[float],
        gyro_frd: Sequence[float],
        *,
        mag_frd: Sequence[float] | None = None,
        baro: Sequence[float] | None = None,
        gps: tuple[float, float, float, Sequence[float]] | None = None,
    ) -> list[float] | None:
        """Non-blocking (real-time) HIL step: send sensors, drain once, return latest.

        The lockstep-free sibling of `exchange` for the passive harness. PX4 runs
        real-time (an external controller commands it over DDS), so we do NOT block for
        the actuator reply -- we send the sensors and return the newest
        HIL_ACTUATOR_CONTROLS already waiting, or None if none arrived this step (the
        caller reuses the last-known command). No deadline, never raises: a stalled PX4
        cycle (e.g. while it services a DDS mode switch) can't deadlock the sim -- the
        failure the lockstep `exchange` hits here (per Pegasus's enable_lockstep=False).
        """
        self._send_sensors(
            time_usec, accel_frd, gyro_frd, mag_frd=mag_frd, baro=baro, gps=gps
        )
        latest: list[float] | None = None
        for msg in self._transport.recv(timeout=self._poll):
            if msg.get_type() == "HIL_ACTUATOR_CONTROLS":
                self._received_first = True
                controls, mode = self._codec.actuator_controls(msg)
                self._armed = bool(mode & _ARMED)
                latest = controls
        return latest
