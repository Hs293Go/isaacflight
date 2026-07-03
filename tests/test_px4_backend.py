"""Px4Backend over a loopback -- the full SITL backend with neither PX4 nor Isaac.

A stand-in PX4 (the loopback peer) replies with HIL_ACTUATOR_CONTROLS; the backend's
actuation() should send the sim sensors and return the remapped per-rotor action. Skips
unless the `sitl` group is installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pymavlink")

from pymavlink import mavutil
import torch

from isaacflight.mavlink.hil import GeodeticHome, HilCodec
from isaacflight.mavlink.lockstep import LockstepSession
from isaacflight.mavlink.px4_backend import Px4Backend
from isaacflight.mavlink.transport import loopback_pair
from isaacflight.sensors import ImuMeasurement, LocalPositionMeasurement
from isaacflight.state import State


def _state() -> State:
    z = torch.zeros(1, 3)
    return State(
        position=torch.tensor([[1.0, 2.0, 1.5]]),
        attitude=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        linear_velocity=torch.tensor([[0.5, -0.2, 0.1]]),
        angular_velocity=z.clone(),
        linear_acceleration=z.clone(),
    )


def _px4_actuator_bytes(throttle4):
    mav = mavutil.mavlink.MAVLink(None, srcSystem=1, srcComponent=1)
    controls = list(throttle4) + [0.0] * 12
    return mav.hil_actuator_controls_encode(9, controls, 0, 0).pack(mav)


def test_backend_sends_sensors_and_maps_actuator_to_action():
    """actuation(): PX4 sees HIL_SENSOR+HIL_GPS; throttle 0.75 -> action 0.5."""
    sim, px4 = loopback_pair()
    codec = HilCodec()
    backend = Px4Backend(
        LockstepSession(codec, sim, timeout=1.0), codec, home=GeodeticHome(), n_rotors=4
    )
    backend.update_state(_state())
    backend.update_sensor(
        "imu",
        ImuMeasurement(accel=torch.tensor([[0.0, 0.0, 9.81]]), gyro=torch.zeros(1, 3)),
    )
    backend.update_sensor(
        "gps", LocalPositionMeasurement(position=torch.tensor([[1.0, 2.0, 1.5]]))
    )

    px4.send(_px4_actuator_bytes([0.75, 0.75, 0.75, 0.75]))  # PX4 reply waiting
    act = backend.actuation()

    assert act.rotor.shape == (1, 4)
    assert torch.allclose(act.rotor, torch.full((1, 4), 0.5), atol=1e-5)  # 2*0.75-1
    types = {m.get_type() for m in px4.recv()}
    assert "HIL_SENSOR" in types
    assert "HIL_GPS" in types


def test_backend_idles_motors_during_warmup():
    """No PX4 reply yet (warmup) -> actuation() returns motors-off (-1), no block."""
    sim, _px4 = loopback_pair()
    codec = HilCodec()
    backend = Px4Backend(
        LockstepSession(codec, sim, timeout=0.05), codec, home=GeodeticHome()
    )
    backend.update_state(_state())
    backend.update_sensor(
        "imu",
        ImuMeasurement(accel=torch.tensor([[0.0, 0.0, 9.81]]), gyro=torch.zeros(1, 3)),
    )
    act = backend.actuation()
    assert torch.allclose(act.rotor, torch.full((1, 4), -1.0))


def test_backend_idles_when_px4_streams_zero_controls():
    """Disarmed PX4 memsets HIL_ACTUATOR_CONTROLS to zero -> motors idle at -1.

    PX4's SimulatorMavlink fills the outputs only when armed, so a disarmed craft
    streams all-zero controls; 2*0-1 = -1 idles the motors without any arm gate.
    """
    sim, px4 = loopback_pair()
    codec = HilCodec()
    backend = Px4Backend(
        LockstepSession(codec, sim, timeout=1.0), codec, home=GeodeticHome(), n_rotors=4
    )
    backend.update_state(_state())
    backend.update_sensor(
        "imu",
        ImuMeasurement(accel=torch.tensor([[0.0, 0.0, 9.81]]), gyro=torch.zeros(1, 3)),
    )
    px4.send(_px4_actuator_bytes([0.0, 0.0, 0.0, 0.0]))
    act = backend.actuation()
    assert torch.allclose(act.rotor, torch.full((1, 4), -1.0))  # 2*0-1 = -1


def test_hil_gps_is_sent_once_per_fresh_fix_not_every_step():
    """A GPS fix is consumed -> HIL_GPS goes out on that step, not resent the next."""
    sim, px4 = loopback_pair()
    codec = HilCodec()
    backend = Px4Backend(
        LockstepSession(codec, sim, timeout=1.0), codec, home=GeodeticHome(), n_rotors=4
    )
    backend.update_state(_state())
    imu = ImuMeasurement(accel=torch.tensor([[0.0, 0.0, 9.81]]), gyro=torch.zeros(1, 3))
    backend.update_sensor("imu", imu)
    backend.update_sensor(
        "gps", LocalPositionMeasurement(position=torch.tensor([[1.0, 2.0, 1.5]]))
    )
    px4.send(_px4_actuator_bytes([0.5, 0.5, 0.5, 0.5]))
    backend.actuation()
    assert "HIL_GPS" in {m.get_type() for m in px4.recv()}  # fresh fix -> sent

    backend.update_sensor("imu", imu)  # IMU fresh, but NO new GPS this step
    px4.send(_px4_actuator_bytes([0.5, 0.5, 0.5, 0.5]))
    backend.actuation()
    assert "HIL_GPS" not in {m.get_type() for m in px4.recv()}  # consumed -> not resent


def test_backend_requires_state_and_imu():
    """actuation() before any State/IMU update raises rather than sending garbage."""
    sim, _px4 = loopback_pair()
    codec = HilCodec()
    backend = Px4Backend(LockstepSession(codec, sim), codec, home=GeodeticHome())
    with pytest.raises(RuntimeError):
        backend.actuation()


def test_motor_order_permutation_is_applied():
    """motor_order reindexes PX4's outputs onto the airframe's rotor order."""
    sim, px4 = loopback_pair()
    codec = HilCodec()
    backend = Px4Backend(
        LockstepSession(codec, sim, timeout=1.0),
        codec,
        home=GeodeticHome(),
        n_rotors=4,
        motor_order=(3, 2, 1, 0),
    )
    backend.update_state(_state())
    backend.update_sensor(
        "imu",
        ImuMeasurement(accel=torch.tensor([[0.0, 0.0, 9.81]]), gyro=torch.zeros(1, 3)),
    )
    px4.send(_px4_actuator_bytes([1.0, 0.0, 0.0, 0.5]))  # throttles per PX4 motor index
    act = backend.actuation()
    # reordered (3,2,1,0) then 2t-1: [0.5,0.0,0.0,1.0] -> [0.0,-1.0,-1.0,1.0]
    assert torch.allclose(act.rotor, torch.tensor([[0.0, -1.0, -1.0, 1.0]]), atol=1e-5)
