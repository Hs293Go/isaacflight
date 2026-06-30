"""MAVLink HIL codec for the PX4 SITL backend: encode sim sensors, decode actuators.

The wire-protocol layer of the autopilot-in-the-loop path -- pure pymavlink, NO isaaclab
and NO torch -- so it unit-tests against a loopback without booting Isaac or PX4 (which
Pegasus's 850-line god-class can't: it welds the wire codec, the lockstep state machine,
and the PX4 process launch together). PX4 HIL is NED-FRD; our `State` exposes NED-FRD
accessors, so the backend feeds those straight in. PX4 only -- no ArduPilot.

The split this enables: `hil` is the codec, the lockstep state machine drives it over a
pluggable transport (real pymavlink or a test loopback), and PX4 process launch is its
own concern -- each unit-testable in isolation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from pymavlink import mavutil

if TYPE_CHECKING:
    from collections.abc import Sequence

_EARTH_RADIUS = 6_378_137.0  # WGS-84 equatorial radius [m]


class SensorBits:
    """`HIL_SENSOR.fields_updated` bitmask: which sim sensors are fresh this msg."""

    # Explicit MAVLink bit indices -- nibble-grouped literals silently dropped a bit and
    # mis-set BARO (PX4 then saw "barometer missing" and refused to arm).
    ACCEL = (1 << 0) | (1 << 1) | (1 << 2)  # 7    (xacc, yacc, zacc)
    GYRO = (1 << 3) | (1 << 4) | (1 << 5)  # 56   (xgyro, ygyro, zgyro)
    MAG = (1 << 6) | (1 << 7) | (1 << 8)  # 448  (xmag, ymag, zmag)
    BARO = (1 << 9) | (1 << 11) | (1 << 12)  # 6656 (abs_pressure, pressure_alt, temp)
    DIFF_PRESS = 1 << 10  # 1024 (diff_pressure)


@dataclass
class GeodeticHome:
    """Local-tangent origin: maps local ENU [m] to geodetic lat/lon/alt for `HIL_GPS`.

    PX4's estimator wants a real geodetic fix; a local sim has none. A flat-earth
    (equirectangular) projection about a home fix is exact enough for SITL over a small
    arena. Defaults to PX4 SITL's Zurich origin.
    """

    lat_deg: float = 47.397742
    lon_deg: float = 8.545594
    alt_m: float = 488.0

    def enu_to_geodetic(
        self, east: float, north: float, up: float
    ) -> tuple[float, float, float]:
        """Local ENU offset [m] -> (lat_deg, lon_deg, alt_m)."""
        lat = self.lat_deg + math.degrees(north / _EARTH_RADIUS)
        cos_lat = math.cos(math.radians(self.lat_deg))
        lon = self.lon_deg + math.degrees(east / (_EARTH_RADIUS * cos_lat))
        return lat, lon, self.alt_m + up


class HilCodec:
    """Encode `HIL_SENSOR`/`HIL_GPS`; decode `HIL_ACTUATOR_CONTROLS`. Frames NED-FRD.

    Wraps a pymavlink encoder/parser; methods return packed bytes (for a transport) and
    parse received bytes back into messages. Stateless apart from the MAVLink seq.
    """

    def __init__(self, system_id: int = 1, component_id: int = 1):
        """Create the MAVLink encoder/parser (no I/O; `file=None`)."""
        self._mav = mavutil.mavlink.MAVLink(
            None, srcSystem=system_id, srcComponent=component_id
        )

    def hil_sensor(
        self,
        time_usec: int,
        accel_frd: Sequence[float],
        gyro_frd: Sequence[float],
        *,
        mag_frd: Sequence[float] | None = None,
        baro: Sequence[float] | None = None,
        fields: int | None = None,
    ) -> bytes:
        """Pack `HIL_SENSOR`. baro = (abs_pressure[hPa], pressure_alt[m], temp[C])."""
        ax, ay, az = accel_frd
        gx, gy, gz = gyro_frd
        mx, my, mz = mag_frd if mag_frd is not None else (0.0, 0.0, 0.0)
        abs_p, press_alt, temp = baro if baro is not None else (0.0, 0.0, 0.0)
        if fields is None:
            fields = SensorBits.ACCEL | SensorBits.GYRO
            if mag_frd is not None:
                fields |= SensorBits.MAG
            if baro is not None:
                fields |= SensorBits.BARO
        msg = self._mav.hil_sensor_encode(
            int(time_usec),
            ax,
            ay,
            az,
            gx,
            gy,
            gz,
            mx,
            my,
            mz,
            abs_p,
            0.0,
            press_alt,
            temp,
            fields,
        )
        return msg.pack(self._mav)

    def hil_gps(
        self,
        time_usec: int,
        lat_deg: float,
        lon_deg: float,
        alt_m: float,
        vel_ned: Sequence[float],
        *,
        fix_type: int = 3,
        eph: float = 0.3,
        epv: float = 0.4,
        satellites: int = 12,
    ) -> bytes:
        """Pack `HIL_GPS` from a geodetic fix + NED velocity [m/s]."""
        vn, ve, vd = vel_ned
        cog = math.degrees(math.atan2(ve, vn)) % 360.0
        msg = self._mav.hil_gps_encode(
            int(time_usec),
            fix_type,
            int(lat_deg * 1e7),
            int(lon_deg * 1e7),
            int(alt_m * 1e3),
            int(eph * 100),
            int(epv * 100),
            int(math.hypot(vn, ve) * 100),
            int(vn * 100),
            int(ve * 100),
            int(vd * 100),
            int(cog * 100),
            satellites,
        )
        return msg.pack(self._mav)

    def heartbeat(self) -> bytes:
        """Pack a generic HEARTBEAT (PX4 expects ~1 Hz to keep the link alive)."""
        msg = self._mav.heartbeat_encode(
            mavutil.mavlink.MAV_TYPE_GENERIC,
            mavutil.mavlink.MAV_AUTOPILOT_INVALID,
            0,
            0,
            0,
        )
        return msg.pack(self._mav)

    def decode(self, data: bytes) -> list:
        """Parse raw bytes into a list of decoded MAVLink messages (empty if none)."""
        return self._mav.parse_buffer(data) or []

    @staticmethod
    def actuator_controls(msg) -> tuple[list[float], int]:
        """From a `HIL_ACTUATOR_CONTROLS` msg -> (normalized controls, mode flags)."""
        return list(msg.controls), int(msg.mode)
