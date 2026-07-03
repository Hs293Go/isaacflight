"""Px4CommandLink over a loopback -- the GCS command/telemetry link, no Isaac, no PX4.

A fake PX4 (the other end of `loopback_pair`) heartbeats, ACKs commands, and streams
LOCAL_POSITION_NED/STATUSTEXT; the link parses it into `LinkStatus`. Skips unless the
`sitl` group (pymavlink) is installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pymavlink")

from pymavlink import mavutil
import torch

from isaacflight.mavlink import px4_commands
from isaacflight.mavlink.command_link import PARAM_REAL32, Px4CommandLink
from isaacflight.mavlink.setpoints import PositionTarget
from isaacflight.mavlink.transport import loopback_pair

_M = mavutil.mavlink


class _FakePx4:
    """The autopilot end of the loopback: encode heartbeats/acks/telemetry as PX4."""

    def __init__(self, transport):
        self._t = transport
        self._mav = _M.MAVLink(None, srcSystem=1, srcComponent=1)

    def send_heartbeat(self, *, armed: bool = False, custom_mode: int = 0) -> None:
        base = _M.MAV_MODE_FLAG_SAFETY_ARMED if armed else 0
        msg = self._mav.heartbeat_encode(
            _M.MAV_TYPE_QUADROTOR, _M.MAV_AUTOPILOT_PX4, base, custom_mode, 0
        )
        self._t.send(msg.pack(self._mav))

    def send_ack(self, command: int, result: int) -> None:
        self._t.send(self._mav.command_ack_encode(command, result).pack(self._mav))

    def send_local_position(self, x, y, z, vx, vy, vz) -> None:
        msg = self._mav.local_position_ned_encode(0, x, y, z, vx, vy, vz)
        self._t.send(msg.pack(self._mav))

    def send_statustext(self, text: str) -> None:
        msg = self._mav.statustext_encode(_M.MAV_SEVERITY_INFO, text.encode()[:50])
        self._t.send(msg.pack(self._mav))

    def recv(self):
        return self._t.recv()


def _link_and_px4():
    gcs, autopilot = loopback_pair()
    return Px4CommandLink(gcs), _FakePx4(autopilot)


def test_wait_heartbeat_learns_target_and_ignores_our_own_gcs_beacon():
    """wait_heartbeat locks onto the PX4 (autopilot) heartbeat, not a GCS one."""
    link, px4 = _link_and_px4()
    # A stray GCS heartbeat (autopilot INVALID) must NOT be mistaken for the autopilot.
    stray = _M.MAVLink(None, srcSystem=42, srcComponent=0)
    px4._t.send(
        stray.heartbeat_encode(_M.MAV_TYPE_GCS, _M.MAV_AUTOPILOT_INVALID, 0, 0, 0).pack(
            stray
        )
    )
    px4.send_heartbeat()  # the real autopilot (sys 1)
    assert link.wait_heartbeat(timeout=1.0) is True
    assert link.target_system == 1
    assert link.target_component == 1


def test_pump_sends_gcs_heartbeat_and_parses_arm_ack_position_status():
    """One pump: emit our GCS beacon, then latch arm/mode + surface acks/telemetry."""
    link, px4 = _link_and_px4()

    link.send_command(*px4_commands.arm())
    # The fake PX4 sees our COMMAND_LONG (arm) and our GCS heartbeat...
    got = {m.get_type(): m for m in px4.recv()}
    assert "COMMAND_LONG" in got
    assert got["COMMAND_LONG"].command == _M.MAV_CMD_COMPONENT_ARM_DISARM
    assert got["COMMAND_LONG"].param1 == pytest.approx(1.0)  # arm flag

    # ...and replies with an ACK, an armed heartbeat, and an EKF position estimate.
    px4.send_ack(_M.MAV_CMD_COMPONENT_ARM_DISARM, _M.MAV_RESULT_ACCEPTED)
    px4.send_heartbeat(armed=True, custom_mode=123)
    px4.send_local_position(0.0, 0.0, -1.5, 0.0, 0.0, -0.2)  # NED: 1.5 m up, rising
    status = link.pump()

    assert status.armed is True
    assert status.custom_mode == 123
    assert (_M.MAV_CMD_COMPONENT_ARM_DISARM, _M.MAV_RESULT_ACCEPTED) in status.new_acks
    assert status.local_ned is not None
    assert status.local_ned[2] == pytest.approx(-1.5)  # z down
    assert status.local_ned[5] == pytest.approx(-0.2)  # vz down (climbing)

    # A GCS heartbeat reached PX4 (arming needs a live control source).
    beats = {m.type for m in px4.recv() if m.get_type() == "HEARTBEAT"}
    assert _M.MAV_TYPE_GCS in beats


def test_statustext_is_deduped_across_pumps():
    """A repeated STATUSTEXT surfaces once (new_statustexts), then not again."""
    link, px4 = _link_and_px4()
    px4.send_statustext("Preflight: EKF not ready")
    first = link.pump()
    assert first.new_statustexts == ["Preflight: EKF not ready"]

    px4.send_statustext("Preflight: EKF not ready")  # same text again
    second = link.pump()
    assert second.new_statustexts == []  # deduped -- already seen


def test_set_param_sends_a_param_set():
    """set_param encodes a PARAM_SET (INT32) PX4 reads as the value."""
    link, px4 = _link_and_px4()
    link.set_param("UXRCE_DDS_SYNCT", 0)
    got = {m.get_type(): m for m in px4.recv()}
    assert "PARAM_SET" in got
    ps = got["PARAM_SET"]
    pid = ps.param_id if isinstance(ps.param_id, str) else ps.param_id.decode()
    assert pid.rstrip("\x00") == "UXRCE_DDS_SYNCT"
    assert ps.param_value == pytest.approx(0.0)
    assert ps.param_type == _M.MAV_PARAM_TYPE_INT32


def test_set_param_honors_the_given_type_for_float_params():
    """A FLOAT param (COM_DISARM_LAND) goes out as REAL32, not the INT32 default."""
    link, px4 = _link_and_px4()
    link.set_param("COM_DISARM_LAND", 0.0, param_type=PARAM_REAL32)
    ps = {m.get_type(): m for m in px4.recv()}["PARAM_SET"]
    assert ps.param_type == PARAM_REAL32  # else PX4 rejects the type-mismatched set
    pid = ps.param_id if isinstance(ps.param_id, str) else ps.param_id.decode()
    assert pid.rstrip("\x00") == "COM_DISARM_LAND"


def test_send_setpoint_streams_a_position_target_to_px4():
    """send_setpoint puts an encoded SET_POSITION_TARGET_LOCAL_NED on the wire."""
    link, px4 = _link_and_px4()
    link.send_setpoint(PositionTarget(position=torch.tensor([1.0, 2.0, 3.0]), yaw=0.0))
    got = {m.get_type(): m for m in px4.recv()}
    assert "SET_POSITION_TARGET_LOCAL_NED" in got
    sp = got["SET_POSITION_TARGET_LOCAL_NED"]
    assert sp.target_system == 1  # addressed to the autopilot (default)
    assert (sp.x, sp.y, sp.z) == pytest.approx((2.0, 1.0, -3.0))  # ENU -> NED
