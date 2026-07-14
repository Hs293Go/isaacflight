"""Torch-only reference and task tests for X650 variable-cable PPO."""

import torch

from isaacflight import so3
from isaacflight.examples.x650_slung_task import (
    VariableCableTaskCfg,
    VariableCableTrackTask,
    variable_cable_reference,
)
from isaacflight.state import State


def _state(phase: torch.Tensor, cfg: VariableCableTaskCfg) -> State:
    ref = variable_cable_reference(phase, cfg)
    required = ref.acceleration + ref.acceleration.new_tensor([0.0, 0.0, 9.81])
    direction = required / required.norm(dim=-1, keepdim=True)
    drone = ref.position + ref.length[:, None] * direction
    n = phase.shape[0]
    return State(
        position=drone,
        attitude=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, 4),
        linear_velocity=ref.velocity,
        angular_velocity=torch.zeros(n, 3),
        linear_acceleration=torch.zeros(n, 3),
        payload_position=ref.position,
        payload_velocity=ref.velocity,
        cable_length=ref.length,
        cable_velocity=ref.length_rate,
    )


def test_figure8_reference_derivatives_and_level_drone():
    """The PhysX task uses the same exact level-drone cable schedule."""
    cfg = VariableCableTaskCfg(trajectory="tilted_figure8")
    phase = torch.tensor([0.3, 2.0])
    eps = 1e-4
    a = variable_cable_reference(phase, cfg)
    b = variable_cable_reference(phase + eps, cfg)
    dt = eps / (2.0 * torch.pi / cfg.lap_s)
    assert torch.allclose((b.position - a.position) / dt, a.velocity, atol=2e-3)
    assert torch.allclose((b.length - a.length) / dt, a.length_rate, atol=2e-3)
    required = a.acceleration + a.acceleration.new_tensor([0.0, 0.0, 9.81])
    direction = required / required.norm(dim=-1, keepdim=True)
    drone_z = a.position[:, 2] + a.length * direction[:, 2]
    assert torch.allclose(drone_z, torch.full_like(drone_z, 2.5), atol=1e-6)


def test_variable_cable_task_observation_reward_and_limits():
    """Nominal reference state is finite, correctly sized, and not terminated."""
    cfg = VariableCableTaskCfg()
    task = VariableCableTrackTask(2, "cpu", cfg=cfg)
    task.phase[:] = torch.tensor([0.2, 1.2])
    state = _state(task.phase, cfg)
    obs = task.observation(state)
    assert obs.shape == (2, task.BASE_OBS_DIM)
    assert torch.isfinite(obs).all() and torch.isfinite(task.reward(state)).all()
    assert not bool(task.done(state).any())
    nominal_reward = task.reward(state)
    state.cable_length[:] = cfg.maximum_length
    # PhysX enforces the hard length bound; contact is penalized without creating
    # a reset trap while the separate winch controller recovers.
    assert not bool(task.done(state).any())
    assert bool((task.reward(state) < nominal_reward).all())


def test_initial_attitude_aligns_thrust_with_reference_force():
    """Random-phase resets use the reference tilt and exact drone velocity."""
    cfg = VariableCableTaskCfg(trajectory="tilted_figure8")
    task = VariableCableTrackTask(2, "cpu", cfg=cfg)
    task.phase[:] = torch.tensor([0.3, 2.0])
    initial = task.initial_state(torch.arange(2))
    ref = task.reference()
    required = ref.acceleration + ref.acceleration.new_tensor([0.0, 0.0, 9.81])
    direction = required / required.norm(dim=-1, keepdim=True)
    body_z = torch.tensor([0.0, 0.0, 1.0]).expand(2, 3)
    actual = so3.quat_rotate(initial["attitude"], body_z)
    assert torch.allclose(actual, direction, atol=1e-6)
    eps = 1e-4
    later = variable_cable_reference(task.phase + eps, cfg)
    later_required = later.acceleration + later.acceleration.new_tensor(
        [0.0, 0.0, 9.81]
    )
    later_direction = later_required / later_required.norm(dim=-1, keepdim=True)
    later_position = later.position + later.length[:, None] * later_direction
    dt = eps / (2.0 * torch.pi / cfg.lap_s)
    finite_difference = (later_position - initial["position"]) / dt
    assert torch.allclose(finite_difference, initial["linear_velocity"], atol=2e-3)
