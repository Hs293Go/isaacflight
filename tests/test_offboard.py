"""OffboardSession + Px4Commander FSM over a loopback -- no Isaac, no PX4.

A fake PX4 heartbeats and acks; the commander reaches `track` only AFTER pre-streaming,
an OFFBOARD-mode confirmation, and an arm confirmation -- locking down the PX4 offboard
entry precondition (a setpoint stream must precede the mode switch). Skips unless the
`sitl` group (pymavlink) is installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pymavlink")

from types import SimpleNamespace

from pymavlink import mavutil
import torch

from isaacflight import conversions
from isaacflight.mavlink.command_link import Px4CommandLink
from isaacflight.mavlink.offboard import (
    HoverPilot,
    Px4Commander,
    RatePilot,
    WaypointPilot,
    _is_offboard,
)
from isaacflight.mavlink.transport import loopback_pair

_M = mavutil.mavlink
_OFFBOARD = 6 << 16  # PX4 custom_mode: main-mode byte == OFFBOARD


class _FakePx4:
    """Autopilot end of the loopback: heartbeat with mode/arm, read what we're sent."""

    def __init__(self, transport):
        self._t = transport
        self._mav = _M.MAVLink(None, srcSystem=1, srcComponent=1)

    def heartbeat(self, *, armed: bool = False, custom_mode: int = 0) -> None:
        base = _M.MAV_MODE_FLAG_SAFETY_ARMED if armed else 0
        msg = self._mav.heartbeat_encode(
            _M.MAV_TYPE_QUADROTOR, _M.MAV_AUTOPILOT_PX4, base, custom_mode, 0
        )
        self._t.send(msg.pack(self._mav))

    def drain(self) -> list:
        return self._t.recv()


def _commander(*, prestream: int = 2, retry: int = 1):
    gcs, autopilot = loopback_pair()
    link = Px4CommandLink(gcs)
    pilot = HoverPilot(torch.tensor([0.0, 0.0, 1.5]))
    cmd = Px4Commander(link, pilot, prestream_steps=prestream, retry_steps=retry)
    return cmd, _FakePx4(autopilot)


def _commands(msgs) -> list[int]:
    return [m.command for m in msgs if m.get_type() == "COMMAND_LONG"]


def test_is_offboard_reads_the_custom_mode_main_byte():
    assert _is_offboard(_OFFBOARD)
    assert not _is_offboard(4 << 16)  # AUTO
    assert not _is_offboard(0)


def test_prestream_streams_setpoints_without_requesting_offboard():
    """During pre-stream a setpoint flows every step, but no mode/arm command yet."""
    cmd, px4 = _commander(prestream=3)
    cmd.update(None, 0.0)
    assert cmd.state == "pre_stream"
    msgs = px4.drain()
    types = {m.get_type() for m in msgs}
    assert "SET_POSITION_TARGET_LOCAL_NED" in types  # the >=2 Hz precondition stream
    assert _commands(msgs) == []  # NOT yet requesting OFFBOARD / arming


def test_full_sequence_reaches_track_only_after_offboard_then_arm():
    """pre-stream -> DO_SET_MODE(OFFBOARD) -> confirm -> ARM -> confirm -> track."""
    cmd, px4 = _commander(prestream=2, retry=1)

    cmd.update(None, 0.0)  # streamed 1
    cmd.update(None, 0.0)  # streamed 2 -> request_offboard + DO_SET_MODE
    assert cmd.state == "request_offboard"
    assert _M.MAV_CMD_DO_SET_MODE in _commands(px4.drain())
    assert not cmd.ready

    px4.heartbeat(custom_mode=_OFFBOARD)  # PX4 confirms OFFBOARD is active
    cmd.update(None, 0.0)  # pump sees it -> arm + ARM_DISARM
    assert cmd.state == "arm"
    assert _M.MAV_CMD_COMPONENT_ARM_DISARM in _commands(px4.drain())

    px4.heartbeat(armed=True, custom_mode=_OFFBOARD)  # PX4 confirms armed
    cmd.update(None, 0.0)  # pump sees armed -> track
    assert cmd.state == "track"
    assert cmd.ready


def test_arm_is_resent_until_it_takes():
    """Arm is TEMPORARILY_REJECTED until the EKF settles, so the FSM keeps resending."""
    cmd, px4 = _commander(prestream=1, retry=1)
    cmd.update(None, 0.0)  # streamed 1 -> request_offboard
    px4.heartbeat(custom_mode=_OFFBOARD)
    cmd.update(None, 0.0)  # -> arm (1st ARM_DISARM)
    px4.drain()
    # Still not armed (no armed heartbeat): each further step resends arm (retry=1).
    px4.heartbeat(custom_mode=_OFFBOARD)  # offboard, still disarmed
    cmd.update(None, 0.0)
    assert cmd.state == "arm"
    assert _commands(px4.drain()).count(_M.MAV_CMD_COMPONENT_ARM_DISARM) == 1


def _at(pos) -> SimpleNamespace:
    """Minimal state stub: the pilot only reads `state.position[0]`."""
    return SimpleNamespace(position=torch.tensor([pos]))


def test_waypoint_pilot_holds_until_settled_then_advances():
    """Advance only after min_dwell CONSECUTIVE in-tol steps (settle, don't cut)."""
    wps = torch.tensor([[0.0, 0.0, 1.5], [1.0, 0.0, 1.5]])
    pilot = WaypointPilot(wps, tolerance=0.2, min_dwell_steps=2)

    sp = pilot.setpoint(_at([0.0, 0.0, 0.0]), 0.0)  # far below wp0 -> hold wp0
    assert pilot.index == 0
    assert torch.equal(sp.position, wps[0])

    pilot.setpoint(_at([0.0, 0.0, 1.5]), 0.0)  # in tol, dwell 1 (< 2) -> hold
    assert pilot.index == 0
    pilot.setpoint(_at([0.0, 0.0, 1.5]), 0.0)  # in tol, dwell 2 -> advance
    assert pilot.index == 1 and not pilot.done


def test_waypoint_pilot_resets_dwell_when_it_leaves_tolerance():
    """A brief pass-through (not held) must NOT advance -- the dwell counter resets."""
    wps = torch.tensor([[0.0, 0.0, 1.5], [1.0, 0.0, 1.5]])
    pilot = WaypointPilot(wps, tolerance=0.2, min_dwell_steps=3)
    pilot.setpoint(_at([0.0, 0.0, 1.5]), 0.0)  # dwell 1
    pilot.setpoint(_at([0.0, 0.0, 5.0]), 0.0)  # left tol -> dwell resets to 0
    pilot.setpoint(_at([0.0, 0.0, 1.5]), 0.0)  # dwell 1 again
    assert pilot.index == 0  # never reached 3 consecutive -> no advance


def test_waypoint_pilot_reports_done_at_the_last_waypoint():
    """`done` latches once settled at the final waypoint (holds it, no wrap)."""
    wps = torch.tensor([[0.0, 0.0, 1.5], [1.0, 0.0, 1.5]])
    pilot = WaypointPilot(wps, tolerance=0.2, min_dwell_steps=1)
    pilot.setpoint(_at([0.0, 0.0, 1.5]), 0.0)  # settle wp0 -> advance to wp1
    assert pilot.index == 1 and not pilot.done
    pilot.setpoint(_at([1.0, 0.0, 1.5]), 0.0)  # settle wp1 (last)
    assert pilot.done
    # holds the last waypoint (does not wrap to 0)
    sp = pilot.setpoint(_at([1.0, 0.0, 1.5]), 0.0)
    assert pilot.index == 1 and torch.equal(sp.position, wps[1])


def _pose(*, rpy=(0.0, 0.0, 0.0), z=1.5, vz=0.0) -> SimpleNamespace:
    """State stub for RatePilot: attitude (from euler), altitude z, vertical vel vz."""
    att = conversions.euler_xyz_to_quat_xyzw(torch.tensor(rpy))
    return SimpleNamespace(
        attitude=att[None],
        position=torch.tensor([[0.0, 0.0, z]]),
        linear_velocity=torch.tensor([[0.0, 0.0, vz]]),
    )


def test_rate_pilot_emits_rate_and_thrust_not_attitude():
    """A body-rate + thrust target: attitude ignored, rates + collective commanded."""
    sp = RatePilot(target_alt=1.5).setpoint(_pose(), 0.0)
    assert sp.attitude is None and sp.body_rate is not None and sp.thrust is not None


def test_rate_pilot_levels_roll_pitch_and_lifts_when_low():
    """Tilted + below target: body-rate opposes tilt, collective rises past hover."""
    pilot = RatePilot(target_alt=1.5, hover_thrust=0.5, kp_att=5.0, kp_alt=0.2)
    sp = pilot.setpoint(_pose(rpy=(0.1, -0.05, 0.0), z=1.0, vz=0.2), 0.0)
    assert sp.body_rate[0] < 0.0  # +roll -> negative roll-rate (level)
    assert sp.body_rate[1] > 0.0  # -pitch -> positive pitch-rate (level)
    assert sp.thrust > 0.5  # below target (kd damps the 0.2 m/s climb) -> above hover


def test_rate_pilot_passes_the_commanded_yaw_rate_at_a_settled_hover():
    """Level + at target: only the commanded yaw-rate remains, thrust == hover."""
    pilot = RatePilot(target_alt=1.5, hover_thrust=0.5, yaw_rate=0.5)
    sp = pilot.setpoint(_pose(rpy=(0.0, 0.0, 0.0), z=1.5, vz=0.0), 0.0)
    assert sp.body_rate[0] == pytest.approx(0.0)  # level -> no roll-rate
    assert sp.body_rate[1] == pytest.approx(0.0)  # level -> no pitch-rate
    assert sp.body_rate[2] == pytest.approx(0.5)  # commanded yaw-rate (FLU)
    assert sp.thrust == pytest.approx(0.5)  # at target -> hover collective
