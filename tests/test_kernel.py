"""Kernel unit tests -- torch-only, no sim boot.

Covers the import boundary (the kernel must NOT pull isaaclab/isaacsim), the frame
conversions, the QuadrotorPlant allocation, the State NED accessors, and the HoverTask.
Run: env -u PYTHONPATH uv run --directory . pytest -q tests/test_kernel.py
"""

import sys

import torch

import isaacflight
from isaacflight import QuadrotorPlant, conversions
from isaacflight.state import State
from isaacflight.tasks import HoverTask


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
    """Obs is 13-d; reward ~ -distance; done fires below floor and outside the box."""
    task = HoverTask(num_envs=3, device="cpu", target=(0.0, 0.0, 1.5))
    pos = torch.tensor([[0.0, 0.0, 1.5], [0.0, 0.0, 0.05], [20.0, 0.0, 1.5]])
    state = _state_at(pos)
    obs = task.observation(state)
    assert obs.shape == (3, HoverTask.OBS_DIM)
    rew = task.reward(state)
    assert torch.isclose(rew[0], torch.tensor(0.0), atol=1e-6)  # at target
    assert rew[2] < rew[0]  # far is worse
    done = task.done(state)
    assert not bool(done[0])  # holding
    assert bool(done[1])  # below floor
    assert bool(done[2])  # out of the box
