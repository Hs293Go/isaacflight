"""Lockstep FSM over a loopback transport -- no PX4, no Isaac.

The thing Pegasus's design forbids: exercise the full lockstep handshake (and its
TIMEOUT) against an in-memory PX4 stand-in. Skips unless the `sitl` group is installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pymavlink")

from pymavlink import mavutil

from isaacflight.mavlink.hil import HilCodec
from isaacflight.mavlink.lockstep import LockstepSession, LockstepTimeoutError
from isaacflight.mavlink.transport import loopback_pair

_ARMED = mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED


def _px4_actuator_bytes(controls4, *, armed=True):
    """Encode a PX4-style HIL_ACTUATOR_CONTROLS (16 outputs, quad on 0..3)."""
    mav = mavutil.mavlink.MAVLink(None, srcSystem=1, srcComponent=1)
    controls = list(controls4) + [0.0] * (16 - len(controls4))
    mode = _ARMED if armed else 0
    return mav.hil_actuator_controls_encode(7, controls, mode, 0).pack(mav)


def test_exchange_sends_sensors_and_returns_actuator():
    """One exchange: PX4 side sees HIL_SENSOR; the session returns the motor outputs."""
    sim, px4 = loopback_pair()
    session = LockstepSession(HilCodec(), sim, timeout=1.0)

    # PX4 stand-in has already replied with actuator commands (sits in the sim inbox).
    px4.send(_px4_actuator_bytes([0.6, 0.55, 0.62, 0.58], armed=True))

    out = session.exchange(
        time_usec=1000, accel_frd=(0.0, 0.0, 9.81), gyro_frd=(0.0, 0.0, 0.0)
    )
    assert len(out) == 16
    assert out[0] == pytest.approx(0.6, abs=1e-6)
    assert session.armed

    # the PX4 side received the HIL_SENSOR (and a HEARTBEAT) the session sent
    types = {m.get_type() for m in px4.recv()}
    assert "HIL_SENSOR" in types
    assert "HEARTBEAT" in types


def test_exchange_warmup_returns_none_without_blocking():
    """Before the first actuator (PX4 initializing) exchange returns None, no block."""
    sim, _px4 = loopback_pair()
    session = LockstepSession(HilCodec(), sim, timeout=0.05)
    assert session.exchange(1000, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)) is None


def test_exchange_times_out_after_lockstep_established():
    """Once the first actuator arrived, a later silent PX4 raises a timeout."""
    sim, px4 = loopback_pair()
    session = LockstepSession(HilCodec(), sim, timeout=0.05, poll=0.002)
    px4.send(_px4_actuator_bytes([0.5, 0.5, 0.5, 0.5], armed=True))
    assert session.exchange(1000, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)) is not None
    with pytest.raises(LockstepTimeoutError):  # now PX4 goes silent
        session.exchange(2000, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0))


def test_disarmed_actuator_clears_armed_flag():
    """A disarmed HIL_ACTUATOR_CONTROLS leaves session.armed False."""
    sim, px4 = loopback_pair()
    session = LockstepSession(HilCodec(), sim, timeout=1.0)
    px4.send(_px4_actuator_bytes([0.0, 0.0, 0.0, 0.0], armed=False))
    session.exchange(1, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0))
    assert not session.armed


def test_poll_is_nonblocking_and_returns_latest_actuator():
    """poll (real-time path): sends sensors, returns the newest waiting actuator."""
    sim, px4 = loopback_pair()
    session = LockstepSession(HilCodec(), sim, timeout=1.0)
    # two actuator frames queued -> poll returns the LATEST (freshest command).
    px4.send(_px4_actuator_bytes([0.3, 0.3, 0.3, 0.3], armed=True))
    px4.send(_px4_actuator_bytes([0.7, 0.7, 0.7, 0.7], armed=True))
    out = session.poll(1000, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0))
    assert out is not None and out[0] == pytest.approx(0.7, abs=1e-6)
    assert session.armed
    assert "HIL_SENSOR" in {m.get_type() for m in px4.recv()}


def test_poll_returns_none_when_no_actuator_waiting():
    """No actuator queued -> poll returns None immediately (caller reuses last)."""
    sim, _px4 = loopback_pair()
    session = LockstepSession(HilCodec(), sim, timeout=1.0)
    assert session.poll(1000, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)) is None


def test_poll_never_deadlocks_when_px4_is_silent():
    """The point of poll: a silent PX4 returns None, never raises (unlike exchange)."""
    sim, px4 = loopback_pair()
    session = LockstepSession(HilCodec(), sim, timeout=0.05, poll=0.002)
    px4.send(_px4_actuator_bytes([0.5, 0.5, 0.5, 0.5], armed=True))
    assert session.poll(1000, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)) is not None
    # PX4 now silent (skipped a cycle for a DDS mode switch) -> poll copes, no raise.
    assert session.poll(2000, (0.0, 0.0, 9.81), (0.0, 0.0, 0.0)) is None
