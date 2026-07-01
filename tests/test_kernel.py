"""Kernel unit tests -- torch-only, no sim boot.

Covers the import boundary (the kernel must NOT pull isaaclab/isaacsim), the frame
conversions, the QuadrotorPlant allocation, the State NED accessors, and the HoverTask.
Run: env -u PYTHONPATH uv run --directory . pytest -q tests/test_kernel.py
"""

import sys

import torch

import isaacflight
from isaacflight import (
    Quadrotor,
    QuadrotorPlant,
    conversions,
    so3,
)
from isaacflight.state import State
from isaacflight.tasks import HoverTask, RaceTask


def test_kernel_imports_without_isaac():
    """The kernel is torch-native: importing it must not boot Isaac Lab / Isaac Sim."""
    assert "isaaclab" not in sys.modules
    assert "isaacsim" not in sys.modules
    # the public surface is present
    for name in ("Vehicle", "Task", "State", "Actuation", "QuadrotorPlant"):
        assert hasattr(isaacflight, name)


def test_frame_conversions_are_self_inverse():
    """ENU<->NED, FLU<->FRD, and the aero<->isaac quat swap each undo themselves."""
    v = torch.randn(5, 3)
    assert torch.allclose(conversions.vec_enu_ned(conversions.vec_enu_ned(v)), v)
    assert torch.allclose(conversions.vec_flu_frd(conversions.vec_flu_frd(v)), v)
    q = torch.randn(5, 4)
    q /= torch.linalg.norm(q, dim=-1, keepdim=True)
    back = conversions.quat_aero_isaac(conversions.quat_aero_isaac(q))
    assert torch.allclose(back, q, atol=1e-6)


def test_euler_quat_round_trip():
    """euler_xyz -> quat -> euler_xyz recovers the angles within the principal range."""
    e = (torch.rand(8, 3) - 0.5) * torch.tensor([2.0, 1.0, 2.0])  # safe pitch range
    q = conversions.euler_xyz_to_quat_xyzw(e)
    e2 = conversions.quat_xyzw_to_euler_xyz(q)
    assert torch.allclose(e, e2, atol=1e-5)


def test_quat_rotate_identity():
    """Rotating by the identity quaternion [0,0,0,1] is a no-op."""
    v = torch.randn(4, 3)
    q = torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(4, 4)
    assert torch.allclose(conversions.quat_rotate_xyzw(q, v), v, atol=1e-6)


def test_plant_hover_is_pure_lift():
    """Four equal thrusts -> collective +z force, zero torque."""
    plant = QuadrotorPlant.sourceone_racer()
    force, torque = plant(torch.ones(3, 4))
    assert torch.allclose(force[:, :2], torch.zeros(3, 2), atol=1e-6)
    assert torch.allclose(force[:, 2], torch.full((3,), 4.0), atol=1e-6)
    assert torch.allclose(torque, torch.zeros(3, 3), atol=1e-6)


def test_plant_differential_torque_signs():
    """Heavier +y rotors roll (+x torque); heavier +x rotors pitch (-y torque)."""
    plant = QuadrotorPlant.sourceone_racer()  # order (-x,-y),(+x,-y),(-x,+y),(+x,+y)
    _, t_roll = plant(torch.tensor([[1.0, 1.0, 2.0, 2.0]]))  # +y heavy
    assert t_roll[0, 0] > 0  # +x (roll)
    _, t_pitch = plant(torch.tensor([[1.0, 2.0, 1.0, 2.0]]))  # +x heavy
    assert t_pitch[0, 1] < 0  # -y (pitch)


def test_state_ned_accessors():
    """ENU (1,2,3) -> NED (2,1,-3); ENU-identity body -> NED yaw +pi/2 (East)."""
    state = State(
        position=torch.tensor([1.0, 2.0, 3.0]).expand(2, 3),
        attitude=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(2, 4),
        linear_velocity=torch.zeros(2, 3),
        angular_velocity=torch.zeros(2, 3),
        linear_acceleration=torch.zeros(2, 3),
    )
    assert torch.allclose(state.position_ned()[0], torch.tensor([2.0, 1.0, -3.0]))
    # Identity FLU-in-ENU points East; NED yaw = +pi/2, roll/pitch 0.
    euler = state.euler_ned_frd()
    assert torch.allclose(euler[:, :2], torch.zeros(2, 2), atol=1e-6)
    assert torch.allclose(euler[:, 2], torch.full((2,), torch.pi / 2), atol=1e-6)


def _state_at(pos):
    n = pos.shape[0]
    return State(
        position=pos,
        attitude=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, 4),
        linear_velocity=torch.zeros(n, 3),
        angular_velocity=torch.zeros(n, 3),
        linear_acceleration=torch.zeros(n, 3),
    )


def test_hover_task_obs_reward_done():
    """Obs is 13-d; reward is positive-dominant (alive + proximity); done fires."""
    task = HoverTask(num_envs=3, device="cpu", target=(0.0, 0.0, 1.5))
    pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 0.05], [20.0, 0.0, 1.5]])
    state = _state_at(pos)
    obs = task.observation(state)
    assert obs.shape == (3, HoverTask.OBS_DIM)
    rew = task.reward(state)
    # at rest at the target: alive + pos_weight * proximity(=1), no velocity penalties
    at_target = task._alive + task._pos_weight
    assert torch.isclose(rew[0], torch.tensor(at_target), atol=1e-6)
    assert rew[2] < rew[0]  # far is worse (proximity -> 0)
    assert rew[2] > 0.0  # ...but still positive: alive bonus removes the suicide route
    done = task.done(state)
    assert not bool(done[0])  # holding
    assert bool(done[1])  # below floor
    assert bool(done[2])  # out of the box


def test_race_task_progress_pass_and_crash():
    """RaceTask: closing progress + gate pass advance the target; a crash ends it."""
    task = RaceTask(num_envs=2, device="cpu")  # default track: gate 0 at (2, 0, 1.5)
    task.pre_step(_state_at(torch.tensor([[1.0, 0.0, 1.5], [1.0, 0.0, 1.5]])))
    # env0: crosses gate 0's plane inside the window; env1: dives below the floor (z<0)
    new = _state_at(torch.tensor([[2.1, 0.0, 1.5], [1.0, 0.0, -0.5]]))
    task.post_step(new)

    assert task.observation(new).shape == (2, RaceTask.OBS_DIM)
    assert bool(task._passed[0]) and not bool(task._crashed[0])
    assert int(task._target_gate[0]) == 1 and int(task._gates_passed[0]) == 1
    assert task._progress[0] > 0  # moved closer to the gate

    rew, done = task.reward(new), task.done(new)
    assert rew[0] > task._gate_bonus  # progress + the gate bonus
    assert not bool(done[0])
    # env1 crashed: target stays, reward is the crash penalty, episode ends
    assert bool(task._crashed[1]) and int(task._target_gate[1]) == 0
    assert torch.isclose(rew[1], torch.tensor(RaceTask.CRASH_REWARD))
    assert bool(done[1])

    task.reset(torch.tensor([1]))  # the crashed env resets its race state
    assert int(task._target_gate[1]) == 0 and not bool(task._crashed[1])


def test_race_task_off_window_crossing_not_fatal_by_default():
    """Off-window gate-plane crossing is a no-op by default, fatal only if opted in."""
    # gate 0 at (2,0,1.5), normal (+x); cross the x=2 plane far off-window (y=5)
    old = _state_at(torch.tensor([[1.0, 5.0, 1.5]]))
    new = _state_at(torch.tensor([[3.0, 5.0, 1.5]]))

    task = RaceTask(num_envs=1, device="cpu")  # collide_crash=False (scaffold default)
    task.pre_step(old)
    task.post_step(new)
    assert not bool(task._passed[0]) and not bool(task._crashed[0])  # plain no-op

    strict = RaceTask(num_envs=1, device="cpu", collide_crash=True)  # IDR semantics
    strict.pre_step(old)
    strict.post_step(new)
    assert bool(strict._crashed[0])  # off-window crossing is a fatal collision


def test_race_task_spawn_behind_random_gate():
    """initial_state spawns behind a random gate with bounded-DR attitude/velocity."""
    task = RaceTask(num_envs=8, device="cpu")
    spawn = task.initial_state(torch.arange(8))
    assert spawn["position"].shape == (8, 3)
    # attitude is a (randomized) unit quaternion; roll/pitch stay within tilt_bound
    assert torch.allclose(spawn["attitude"].norm(dim=-1), torch.ones(8), atol=1e-6)
    roll_pitch = so3.quat_to_euler(spawn["attitude"])[:, :2].abs()
    assert (roll_pitch <= task._tilt_bound + 1e-5).all()
    assert (spawn["linear_velocity"].abs() <= task._vel_bound).all()
    g = task._target_gate  # initial_state sets the target to the spawn-behind gate
    assert (g >= 0).all() and (g < task._num_gates).all()
    expected = task._gate_pos[g] - task._dist_back * task._gate_normal[g]
    assert torch.allclose(spawn["position"], expected)


def test_quadrotor_linear_motor_and_twr():
    """Quadrotor + InstantMotor: linear curve, no reaction, ~4:1 TWR; step -> wrench."""
    quad = Quadrotor.sourceone_racer(max_thrust=4.6)  # InstantMotor
    a = torch.tensor([[-1.0, -1, -1, -1], [1.0, 1, 1, 1], [0.0, 0, 0, 0]])
    thrust, reaction = quad._motor.step(a, 0.01)
    assert reaction is None  # InstantMotor models no dW reaction
    assert torch.allclose(thrust[0], torch.zeros(4), atol=1e-6)  # -1 -> 0
    assert torch.allclose(thrust[1], torch.full((4,), 4.6), atol=1e-6)  # +1 -> max
    assert torch.allclose(thrust[2], torch.full((4,), 2.3), atol=1e-6)  # 0 -> half
    assert 3.5 < quad.thrust_to_weight(0.4724) < 4.5  # ~4:1 TWR at 0.472 kg
    # step -> wrench: symmetric command -> pure +z collective, zero torque
    force, torque = quad.step(torch.zeros(2, 4), 0.01)  # action 0 -> 2.3 N/rotor
    assert torch.allclose(torque, torch.zeros(2, 3), atol=1e-6)
    assert torch.allclose(force[:, 2], torch.full((2,), 9.2), atol=1e-3)  # 4 * 2.3


def test_quadrotor_classical_motor_lag_and_dw_reaction():
    """Quadrotor + LaggedMotor: motor lag + the OQCRL dW yaw reaction (one airframe)."""
    q = Quadrotor.classical_racer(num_envs=2, device="cpu", max_thrust=4.6)
    dt = 0.01
    # hover (action 0, w=0.5): collective 4*4.6*0.25 ~ m*g, symmetric -> 0 torque
    f, t = q.step(torch.zeros(2, 4), dt)
    assert torch.allclose(f[:, 2], torch.full((2,), 4.6), atol=1e-4)
    assert torch.allclose(t, torch.zeros(2, 3), atol=1e-5)
    # full-throttle step: the motor LAGS (w climbs 0.5 -> ~0.67, not instantly to 1.0)
    q.reset()
    q.step(torch.ones(2, 4), dt)
    assert (q._motor._w > 0.5).all() and (q._motor._w < 0.9).all()
    # differential throttle -> a nonzero dW yaw reaction (PhysX integrates it)
    q.reset()
    _, t_yaw = q.step(torch.tensor([[1.0, -1.0, -1.0, 1.0]]).expand(2, 4), dt)
    assert t_yaw[:, 2].abs().min() > 1e-3
