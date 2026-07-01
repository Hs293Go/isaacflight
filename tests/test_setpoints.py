"""Offboard setpoint messages: derived type_mask + ENU-FLU -> NED-FRD, no PX4.

Encode -> decode round-trips through a bare pymavlink parser (no socket, no autopilot);
the type_mask is asserted vs the spec and the frame conversion vs `conversions`. Skips
unless the `sitl` group (pymavlink) is installed.
"""

from __future__ import annotations

import math

import pytest

pytest.importorskip("pymavlink")

from pymavlink import mavutil
import torch

from isaacflight import conversions
from isaacflight.mavlink.setpoints import (
    AttitudeTarget,
    PositionTarget,
    _enu_yaw_to_ned,
)

_M = mavutil.mavlink


def _decode(data: bytes):
    """Parse packed bytes into the single decoded MAVLink message."""
    msgs = _M.MAVLink(None).parse_buffer(data)
    assert msgs and len(msgs) == 1
    return msgs[0]


def _encode(target):
    """Encode a target with a throwaway GCS encoder (target sys/comp default 1/1)."""
    return target.encode(_M.MAVLink(None, srcSystem=255, srcComponent=0))


# --- type_mask derivation (ignore bit SET for every field NOT provided) -------------


def test_position_only_mask_ignores_vel_accel_and_yaw_rate():
    m = PositionTarget(position=torch.tensor([1.0, 2.0, 3.0]), yaw=0.0).type_mask
    # keep x,y,z (0..2) and yaw (10); ignore vel (3..5), accel (6..8), yaw_rate (11).
    assert m == (0b111000 | 0b111000000 | (1 << 11))
    for bit in (0, 1, 2, 10):  # position + yaw are NOT ignored
        assert not (m & (1 << bit))


def test_velocity_only_mask_ignores_position_accel_and_yaw():
    m = PositionTarget(velocity=torch.tensor([1.0, 0.0, 0.0])).type_mask
    assert m == (0b111 | 0b111000000 | (1 << 10) | (1 << 11))
    for bit in (3, 4, 5):  # velocity is NOT ignored
        assert not (m & (1 << bit))


def test_attitude_target_masks():
    q = torch.tensor([0.0, 0.0, 0.0, 1.0])
    w = torch.tensor([0.1, 0.2, 0.3])
    assert AttitudeTarget(attitude=q, thrust=0.5).type_mask == 0b111  # ignore rates
    assert AttitudeTarget(body_rate=w, thrust=0.5).type_mask == (1 << 7)  # ignore att
    assert AttitudeTarget(thrust=0.5).type_mask == (0b111 | (1 << 7))  # rates + att


# --- frame conversion at the wire (ENU-FLU authored -> NED-FRD sent) ----------------


def test_position_target_converts_enu_to_ned_local_frame():
    tgt = PositionTarget(position=torch.tensor([1.0, 2.0, 3.0]), yaw=0.0)  # E,N,U
    msg = _decode(_encode(tgt))
    assert msg.get_type() == "SET_POSITION_TARGET_LOCAL_NED"
    assert msg.coordinate_frame == _M.MAV_FRAME_LOCAL_NED
    assert msg.type_mask == tgt.type_mask
    assert (msg.x, msg.y, msg.z) == pytest.approx((2.0, 1.0, -3.0))  # N,E,D
    assert msg.yaw == pytest.approx(math.pi / 2.0)  # ENU-yaw 0 (E) == NED heading pi/2


def test_velocity_target_negates_yaw_rate():
    tgt = PositionTarget(velocity=torch.tensor([1.0, 0.0, 0.0]), yaw_rate=0.5)
    msg = _decode(_encode(tgt))
    assert (msg.vx, msg.vy, msg.vz) == pytest.approx((0.0, 1.0, 0.0))  # E->NED
    assert msg.yaw_rate == pytest.approx(-0.5)  # NED heading runs opposite ENU yaw


def test_attitude_target_matches_conversions_and_reorders_to_wxyz():
    q_enu = conversions.euler_xyz_to_quat_xyzw(torch.tensor([0.1, -0.2, 0.3]))
    tgt = AttitudeTarget(attitude=q_enu, body_rate=torch.tensor([1.0, 2.0, 3.0]))
    msg = _decode(_encode(tgt))
    assert msg.get_type() == "SET_ATTITUDE_TARGET"
    qc = conversions.quat_aero_isaac(q_enu).tolist()  # xyzw NED-FRD
    assert list(msg.q) == pytest.approx([qc[3], qc[0], qc[1], qc[2]])  # w,x,y,z
    rates = (msg.body_roll_rate, msg.body_pitch_rate, msg.body_yaw_rate)
    assert rates == pytest.approx((1.0, -2.0, -3.0))  # FLU (x,y,z) -> FRD (x,-y,-z)


# --- the yaw formula, guarded against the quaternion path ----------------------------


@pytest.mark.parametrize("yaw_enu", [0.0, 0.5, -0.7, 1.2, -math.pi / 3])
def test_enu_yaw_to_ned_agrees_with_quat_aero_isaac(yaw_enu):
    """The scalar `pi/2 - yaw` must match a pure-yaw quat routed through conversions."""
    q_enu = conversions.euler_xyz_to_quat_xyzw(torch.tensor([0.0, 0.0, yaw_enu]))
    q_ned = conversions.quat_aero_isaac(q_enu)
    ned_yaw = float(conversions.quat_xyzw_to_euler_xyz(q_ned)[2])
    assert _enu_yaw_to_ned(yaw_enu) == pytest.approx(ned_yaw, abs=1e-6)
