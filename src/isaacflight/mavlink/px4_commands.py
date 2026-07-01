"""PX4 MAVLink command builders -- correct param semantics, unit-testable.

The trap, learned the hard way: `MAV_CMD_NAV_TAKEOFF` param5/param6 are the takeoff
lat/lon, and 0,0 is NULL ISLAND (a real coordinate off Africa), NOT "use current". PX4
returns RESULT_ACCEPTED for 0,0 and then sits on the ground -- a passing "we sent it and
got ACCEPTED" smoke is decoupled from the outcome that matters. So build the takeoff
from a real position (mirroring mavros's takeoff_cb). Altitude is AMSL.

Each builder returns `(command_id, [p1..p7])`; the caller sends it via `command_long`.
This is the layer a headless test CAN lock down (message correctness); whether the
vehicle actually lifts off belongs to live SITL.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pymavlink import mavutil

if TYPE_CHECKING:
    from isaacflight.mavlink.hil import GeodeticHome

_M = mavutil.mavlink


def arm(*, arm_it: bool = True) -> tuple[int, list[float]]:
    """`MAV_CMD_COMPONENT_ARM_DISARM` (param1 = 1 arm / 0 disarm)."""
    return _M.MAV_CMD_COMPONENT_ARM_DISARM, [1.0 if arm_it else 0.0, *([0.0] * 6)]


def auto_takeoff_mode() -> tuple[int, list[float]]:
    """`MAV_CMD_DO_SET_MODE` -> PX4 AUTO.TAKEOFF (main mode AUTO=4, sub TAKEOFF=2)."""
    base = float(_M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED)
    return _M.MAV_CMD_DO_SET_MODE, [base, 4.0, 2.0, 0.0, 0.0, 0.0, 0.0]


def offboard_mode() -> tuple[int, list[float]]:
    """`MAV_CMD_DO_SET_MODE` -> PX4 OFFBOARD (main mode OFFBOARD=6, no sub-mode).

    PX4 only accepts this once a setpoint stream is already arriving at >=2 Hz for >=1 s
    (the offboard session pre-streams first). Confirm it took by reading the autopilot
    HEARTBEAT's `custom_mode` (main byte == 6).
    """
    base = float(_M.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED)
    return _M.MAV_CMD_DO_SET_MODE, [base, 6.0, 0.0, 0.0, 0.0, 0.0, 0.0]


def nav_takeoff(home: GeodeticHome, climb_m: float) -> tuple[int, list[float]]:
    """`MAV_CMD_NAV_TAKEOFF` at the home lat/lon (NOT 0,0) and AMSL altitude.

    Args:
        home: geodetic origin; the craft sits at its local (0, 0).
        climb_m: target height above home [m]; param7 = home AMSL + this.

    Returns:
        (command_id, params): param4 = NaN (keep current yaw), param5/6 = current
        lat/lon (so PX4 doesn't fly to null island), param7 = AMSL target altitude.
    """
    lat, lon, alt = home.enu_to_geodetic(0.0, 0.0, 0.0)
    return _M.MAV_CMD_NAV_TAKEOFF, [0.0, 0.0, 0.0, math.nan, lat, lon, alt + climb_m]
