"""MAVLink HIL codec round-trips -- no PX4, no Isaac (loopback via pymavlink).

Skips unless the `sitl` group is installed (`uv run --group sitl pytest`), so the
default kernel suite stays torch-only.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("pymavlink")

from isaacflight.mavlink.hil import GeodeticHome, HilCodec, SensorBits


def test_hil_sensor_round_trips_accel_gyro():
    """Encode HIL_SENSOR, decode it back: accel/gyro survive and the bitmask is set."""
    codec = HilCodec()
    buf = codec.hil_sensor(
        time_usec=123_456, accel_frd=(0.1, -0.2, 9.81), gyro_frd=(0.01, -0.02, 0.03)
    )
    msgs = codec.decode(buf)
    assert len(msgs) == 1
    m = msgs[0]
    assert m.get_type() == "HIL_SENSOR"
    assert math.isclose(m.xacc, 0.1, abs_tol=1e-4)
    assert math.isclose(m.zacc, 9.81, abs_tol=1e-3)
    assert math.isclose(m.ygyro, -0.02, abs_tol=1e-5)
    assert m.fields_updated & SensorBits.ACCEL
    assert m.fields_updated & SensorBits.GYRO
    assert not (m.fields_updated & SensorBits.MAG)  # no mag passed


def test_hil_sensor_sets_mag_and_baro_bits():
    """Passing mag/baro flips their fields_updated bits."""
    codec = HilCodec()
    buf = codec.hil_sensor(
        time_usec=1,
        accel_frd=(0.0, 0.0, 9.81),
        gyro_frd=(0.0, 0.0, 0.0),
        mag_frd=(0.2, 0.0, 0.4),
        baro=(1013.25, 0.0, 15.0),
    )
    m = codec.decode(buf)[0]
    # Exact bitmask values -- PX4 gates on `(fields & BARO) == BARO`, so a wrong-but-
    # truthy mask silently disables the baro (must be MAVLink bits 9/11/12 = 6656).
    assert SensorBits.ACCEL == 7
    assert SensorBits.GYRO == 56
    assert SensorBits.MAG == 448
    assert SensorBits.BARO == 6656
    assert (m.fields_updated & SensorBits.MAG) == SensorBits.MAG
    assert (m.fields_updated & SensorBits.BARO) == SensorBits.BARO
    assert math.isclose(m.zmag, 0.4, abs_tol=1e-4)
    assert math.isclose(m.abs_pressure, 1013.25, abs_tol=1e-2)


def test_geodetic_home_and_hil_gps_round_trip():
    """A local ENU offset maps to lat/lon near home and survives HIL_GPS."""
    home = GeodeticHome()
    # 100 m East, 50 m North, 10 m up
    lat, lon, alt = home.enu_to_geodetic(100.0, 50.0, 10.0)  # E, N, up [m]
    assert lat > home.lat_deg and lon > home.lon_deg  # NE of home
    assert math.isclose(alt, home.alt_m + 10.0)

    codec = HilCodec()
    buf = codec.hil_gps(1_000, lat, lon, alt, vel_ned=(2.0, -1.0, 0.5))
    m = codec.decode(buf)[0]
    assert m.get_type() == "HIL_GPS"
    assert math.isclose(m.lat / 1e7, lat, abs_tol=1e-6)
    assert math.isclose(m.lon / 1e7, lon, abs_tol=1e-6)
    assert m.vn == 200 and m.vd == 50  # cm/s
    assert m.fix_type == 3


def test_decode_hil_actuator_controls():
    """A PX4-style HIL_ACTUATOR_CONTROLS decodes to normalized motor outputs + mode."""
    from pymavlink import mavutil

    px4 = mavutil.mavlink.MAVLink(None, srcSystem=1, srcComponent=1)
    controls = [0.6, 0.55, 0.62, 0.58] + [0.0] * 12  # 16 outputs; quad on 0..3
    armed = mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED
    buf = px4.hil_actuator_controls_encode(42, controls, armed, 0).pack(px4)

    codec = HilCodec()
    msg = codec.decode(buf)[0]
    assert msg.get_type() == "HIL_ACTUATOR_CONTROLS"
    out, mode = HilCodec.actuator_controls(msg)
    assert len(out) == 16
    assert math.isclose(out[0], 0.6, abs_tol=1e-6)
    assert mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED


def test_geo_mag_wmm_field_at_zurich():
    """WMM field at the default home matches PX4's WMM (EKF2 checkMagField passes).

    EKF2 only fuses the mag -- and thus aligns yaw and arms -- if the strength +
    inclination match its internal WMM within tolerance; pin the values here.
    """
    from isaacflight.mavlink import geo_mag

    lat, lon = GeodeticHome().lat_deg, GeodeticHome().lon_deg  # Zurich
    assert math.isclose(geo_mag.strength_gauss(lat, lon), 0.48, abs_tol=0.05)
    assert math.isclose(geo_mag.inclination_deg(lat, lon), 63.0, abs_tol=2.0)
    assert math.isclose(geo_mag.declination_deg(lat, lon), 2.5, abs_tol=1.0)
    bn, be, bd = geo_mag.field_ned_gauss(lat, lon)
    assert math.isclose(math.hypot(bn, be, bd), 0.48, abs_tol=0.05)  # |F|
    assert bd > 0 and bn > abs(be)  # northern hemisphere: points north + down


def test_px4_command_builders_encode_and_carry_correct_params():
    """Builders pack as a valid COMMAND_LONG (7 floats); NAV_TAKEOFF uses the current
    lat/lon -- NOT 0,0 null island (PX4 accepts that, then never leaves the ground).

    Encoding via the real send path is the message-correctness the headless layer owns;
    asserting param VALUES alone missed a calling-convention bug (a list as param1).
    """
    from pymavlink import mavutil

    from isaacflight.mavlink import px4_commands

    mav = mavutil.mavlink.MAVLink(None, srcSystem=255)
    home = GeodeticHome()  # Zurich
    # every builder must produce 7 floats that pack into a COMMAND_LONG (the send path)
    for command, params in (
        px4_commands.arm(),
        px4_commands.auto_takeoff_mode(),
        px4_commands.nav_takeoff(home, 2.5),
    ):
        assert len(params) == 7
        msg = mav.command_long_encode(1, 1, command, 0, *params)
        assert msg.get_type() == "COMMAND_LONG"
        assert msg.command == command

    command, p = px4_commands.nav_takeoff(home, 2.5)
    assert command == mavutil.mavlink.MAV_CMD_NAV_TAKEOFF
    assert math.isnan(p[3])  # param4 yaw = NaN -> keep current
    assert math.isclose(p[4], home.lat_deg, abs_tol=1e-6)  # param5 = lat
    assert math.isclose(p[5], home.lon_deg, abs_tol=1e-6)  # param6 = lon
    assert abs(p[4]) > 1.0 and abs(p[5]) > 1.0  # NOT null island (Zurich)
    assert math.isclose(p[6], home.alt_m + 2.5, abs_tol=1e-3)  # param7 = AMSL target
