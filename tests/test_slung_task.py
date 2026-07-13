"""PayloadTrackTask unit tests -- torch-only, no sim boot (beside its slung family).

Obs/reward/done over the ring, the loud no-rig failure, the payload-on-ring spawn
consistency (drone L above the reference IS the hang), and the phase/metrics clock.
"""

import math

import torch

from isaacflight import State
from isaacflight.examples.slung_task import PayloadTrackTask


def _state_at(pos):
    """A payload-FREE State (the rig-missing case the task must reject loudly)."""
    n = pos.shape[0]
    return State(
        position=pos,
        attitude=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, 4),
        linear_velocity=torch.zeros(n, 3),
        angular_velocity=torch.zeros(n, 3),
        linear_acceleration=torch.zeros(n, 3),
    )


def _slung_state(payload_pos, payload_vel=None, drone_pos=None):
    """A State with the slung-rig fields: drone 1 m above the payload by default."""
    n = payload_pos.shape[0]
    up = torch.tensor([0.0, 0.0, 1.0])
    return State(
        position=payload_pos + up if drone_pos is None else drone_pos,
        attitude=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, 4),
        linear_velocity=torch.zeros(n, 3),
        angular_velocity=torch.zeros(n, 3),
        linear_acceleration=torch.zeros(n, 3),
        payload_position=payload_pos,
        payload_velocity=torch.zeros(n, 3) if payload_vel is None else payload_vel,
    )


def test_payload_track_obs_reward_done():
    """Obs is 25-d; on-ring beats off-ring (positive-dominant); floors terminate."""
    task = PayloadTrackTask(num_envs=3, device="cpu")
    task._phase[:] = 0.0  # deterministic: the reference sits at (R, 0, alt)
    payload = torch.tensor([
        [1.5, 0.0, 1.0],  # on the ring
        [0.6, 0.0, 1.0],  # 0.9 m inside the ring
        [1.5, 0.0, 0.02],  # payload on the floor
    ])
    state = _slung_state(payload)
    obs = task.observation(state)
    assert obs.shape == (3, PayloadTrackTask.OBS_DIM)
    assert bool(torch.isfinite(obs).all())
    rew = task.reward(state)
    assert rew[0] > rew[1] > 0.0  # off-ring is worse but never suicide-optimal
    done = task.done(state)
    assert not bool(done[0]) and not bool(done[1])
    assert bool(done[2])  # payload under the floor
    # divergence: the payload more than 5 m from its reference terminates
    far = PayloadTrackTask(num_envs=1, device="cpu")
    far._phase[:] = 0.0
    assert bool(far.done(_slung_state(torch.tensor([[7.5, 0.0, 1.0]])))[0])


def test_payload_track_requires_the_rig():
    """Without the composed rig (payload fields None) the task fails loudly."""
    import pytest

    task = PayloadTrackTask(num_envs=1, device="cpu")
    bare = _state_at(torch.zeros(1, 3))  # no payload fields
    with pytest.raises(ValueError, match="slung rig"):
        task.observation(bare)


def test_payload_track_spawn_puts_the_payload_on_the_ring():
    """initial_state: drone L above ref -> the hanging payload lands ON the ring."""
    task = PayloadTrackTask(num_envs=16, device="cpu", cable_length=1.0)
    task.reset(torch.arange(16))
    spawn = task.initial_state(torch.arange(16))
    ref_pos, ref_vel = task._ref()
    hang = spawn["position"] - torch.tensor([0.0, 0.0, 1.0])  # payload after zeroing
    box = 0.1 * math.sqrt(3.0) + 1e-6  # the spawn box's corner radius
    assert float((hang - ref_pos).norm(dim=-1).max()) < box
    assert torch.allclose(spawn["linear_velocity"], ref_vel)  # co-moving
    assert float(task._phase.std()) > 0.5  # phases actually randomized


def test_payload_track_post_step_advances_phase_and_metrics():
    """post_step advances the clock by omega*dt and caches slung_track's metrics."""
    task = PayloadTrackTask(num_envs=2, device="cpu", lap_s=8.0, dt=0.01)
    task._phase[:] = 0.0
    state = _slung_state(torch.tensor([[1.5, 0.0, 1.0], [1.5, 0.0, 1.0]]))
    task.post_step(state)
    want = 2.0 * math.pi / 8.0 * 0.01
    assert torch.allclose(task._phase, torch.full((2,), want))
    m = task.metrics()
    assert set(m) == {"payload_err", "contour_err", "lag_err", "swing_deg"}
    assert float(m["swing_deg"].max()) < 1e-2  # hanging straight down
    task.reset(torch.tensor([1]))  # per-env phase redraw leaves env 0 alone
    assert abs(float(task._phase[0]) - want) < 1e-6
