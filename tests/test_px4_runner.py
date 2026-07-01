"""Px4LockstepRunner over fakes -- the full SITL loop with no Isaac and no PX4.

A fake vehicle + airframe and a loopback `Px4Backend` (a stand-in PX4 replies with
actuator commands) exercise one runner step. Skips unless the `sitl` group is installed.
"""

from __future__ import annotations

import pytest

pytest.importorskip("pymavlink")

from pymavlink import mavutil
import torch

from isaacflight.mavlink.hil import GeodeticHome, HilCodec
from isaacflight.mavlink.lockstep import LockstepSession
from isaacflight.mavlink.px4_backend import Px4Backend
from isaacflight.mavlink.runner import Px4LockstepRunner
from isaacflight.mavlink.transport import loopback_pair
from isaacflight.sensors import Imu, LocalPosition
from isaacflight.state import State

_ARMED = mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED


def _state() -> State:
    z = torch.zeros(1, 3)
    return State(
        position=torch.tensor([[0.0, 0.0, 1.5]]),
        attitude=torch.tensor([[0.0, 0.0, 0.0, 1.0]]),
        linear_velocity=z.clone(),
        angular_velocity=z.clone(),
        linear_acceleration=z.clone(),
    )


class _FakeVehicle:
    def __init__(self, state: State):
        self._state = state
        self.commits = 0
        self.applied: list = []

    def commit_step(self) -> None:
        self.commits += 1

    def read_state(self) -> State:
        return self._state

    def apply_actuation(self, actuation) -> None:
        self.applied.append(actuation)


class _FakeAirframe:
    """Stand-in `Quadrotor`: action -> (per-rotor thrust, yaw); records action."""

    def __init__(self):
        self.last_action = None

    def thrusts(self, action: torch.Tensor, dt: float):
        self.last_action = action
        return action, torch.zeros(action.shape[0])  # thrust = action; no yaw


class _FakeCommander:
    """Stand-in `Px4Commander`: records each (state, t) tick from the runner."""

    def __init__(self):
        self.calls: list = []

    def update(self, state, t: float) -> None:
        self.calls.append((state, t))


def _px4_actuator_bytes(throttle4):
    mav = mavutil.mavlink.MAVLink(None, srcSystem=1, srcComponent=1)
    return mav.hil_actuator_controls_encode(
        9, list(throttle4) + [0.0] * 12, _ARMED, 0
    ).pack(mav)


def test_runner_step_drives_sensors_backend_airframe_and_physics():
    """One step: read, sensors -> PX4, actuator -> force-at-links -> apply -> step."""
    sim, px4 = loopback_pair()
    codec = HilCodec()
    backend = Px4Backend(
        LockstepSession(codec, sim, timeout=1.0), codec, home=GeodeticHome()
    )
    veh = _FakeVehicle(_state())
    air = _FakeAirframe()
    physics_steps = []
    runner = Px4LockstepRunner(
        vehicle=veh,
        airframe=air,
        sensors=[
            Imu(num_envs=1, device="cpu"),
            LocalPosition(num_envs=1, device="cpu"),
        ],
        backend=backend,
        step_physics=lambda: physics_steps.append(1),
        dt=0.004,
    )

    px4.send(_px4_actuator_bytes([0.5, 0.5, 0.5, 0.5]))  # PX4 reply waiting
    runner.step()

    assert veh.commits == 1
    assert len(physics_steps) == 1
    # PX4 received the HIL sensor stream
    assert "HIL_SENSOR" in {m.get_type() for m in px4.recv()}
    # actuator (throttle 0.5 -> action 0.0) reached the airframe, force-at-links applied
    assert air.last_action is not None
    assert torch.allclose(air.last_action, torch.zeros(1, 4), atol=1e-6)
    assert len(veh.applied) == 1 and veh.applied[0].rotor_thrust is not None


def test_runner_adds_external_wrench_to_the_airframe_force():
    """external_wrench (soft ground contact) rides the body_force channel of the apply.

    Locks down the hook used for ground contact -- a force the IMU then measures (now a
    COM body_force alongside the per-rotor thrust), vs a post-hoc state clamp.
    """
    sim, px4 = loopback_pair()
    codec = HilCodec()
    backend = Px4Backend(
        LockstepSession(codec, sim, timeout=1.0), codec, home=GeodeticHome()
    )
    veh = _FakeVehicle(_state())
    air = _FakeAirframe()  # thrust = action (0 at throttle 0.5)
    ground = (torch.tensor([[0.0, 0.0, 4.6]]), torch.zeros(1, 3))  # 4.6 N up
    runner = Px4LockstepRunner(
        vehicle=veh,
        airframe=air,
        sensors=[Imu(num_envs=1, device="cpu")],
        backend=backend,
        step_physics=lambda: None,
        dt=0.004,
        external_wrench=lambda _state: ground,
    )
    px4.send(_px4_actuator_bytes([0.5, 0.5, 0.5, 0.5]))  # throttle 0.5 -> action 0
    runner.step()

    body_force = veh.applied[0].body_force
    assert body_force is not None
    assert torch.isclose(body_force[0, 2], torch.tensor(4.6), atol=1e-5)  # 4.6 N up


def test_runner_ticks_the_offboard_commander_with_state_and_sim_time():
    """The offboard outer loop is ticked once per step with the state + sim time."""
    sim, px4 = loopback_pair()
    codec = HilCodec()
    backend = Px4Backend(
        LockstepSession(codec, sim, timeout=1.0), codec, home=GeodeticHome()
    )
    veh = _FakeVehicle(_state())
    commander = _FakeCommander()
    runner = Px4LockstepRunner(
        vehicle=veh,
        airframe=_FakeAirframe(),
        sensors=[Imu(num_envs=1, device="cpu")],
        backend=backend,
        step_physics=lambda: None,
        dt=0.004,
        commander=commander,
    )
    px4.send(_px4_actuator_bytes([0.5, 0.5, 0.5, 0.5]))
    runner.step()
    px4.send(_px4_actuator_bytes([0.5, 0.5, 0.5, 0.5]))
    runner.step()

    assert len(commander.calls) == 2
    (state0, t0), (_state1, t1) = commander.calls
    assert state0 is veh.read_state()  # ticked with the state read this step
    assert (t0, t1) == pytest.approx((0.0, 0.004))  # sim time advances by dt
