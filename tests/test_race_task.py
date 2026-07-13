"""RaceTask unit tests -- torch-only, no sim boot (the task moved beside its family).

The gate rules, the gate-frame observation invariance (the full-laps lever), the
spawn-behind-a-random-gate distribution, and the figure-8 geometry pinned against
IDR's own start_pos.
"""

import torch

from isaacflight import State, so3
from isaacflight.examples.race_task import (
    FIGURE8_GATE_POS,
    FIGURE8_GATE_YAW,
    RaceTask,
)


def _state_at(pos):
    n = pos.shape[0]
    return State(
        position=pos,
        attitude=torch.tensor([0.0, 0.0, 0.0, 1.0]).expand(n, 4),
        linear_velocity=torch.zeros(n, 3),
        angular_velocity=torch.zeros(n, 3),
        linear_acceleration=torch.zeros(n, 3),
    )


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


def test_race_gate_window_is_gate_frame_not_world_axes():
    """The pass window lives in the GATE plane -- a yawed gate must not use world axes.

    Regression: with the gate at yaw=pi/4, a crossing 0.9 m off-center ALONG THE GATE
    (outside the 0.75 m half-window) keeps world |dx|, |dy| < 0.75, so a world-axis box
    misclassified it as a clean pass. It is a collision.
    """
    yaw = torch.pi / 4
    gp = torch.tensor([2.0, 0.0, 1.5])
    normal = torch.tensor([
        torch.cos(torch.tensor(yaw)),
        torch.sin(torch.tensor(yaw)),
        0.0,
    ])
    lateral = torch.tensor([-normal[1], normal[0], 0.0])  # in-plane, along the gate
    # env0 threads the center; env1 crosses 0.9 m off-center (window half-width 0.75)
    old = torch.stack([gp - 0.1 * normal, gp + 0.9 * lateral - 0.05 * normal])
    new = torch.stack([gp + 0.1 * normal, gp + 0.9 * lateral + 0.05 * normal])
    assert (new[1, :2] - gp[:2]).abs().max() < 0.75  # the world-axis box would pass it

    task = RaceTask(
        num_envs=2,
        device="cpu",
        gate_pos=(tuple(gp.tolist()),),
        gate_yaw=(yaw,),
        collide_crash=True,
    )
    task.pre_step(_state_at(old))
    task.post_step(_state_at(new))
    assert bool(task._passed[0]) and not bool(task._crashed[0])  # center: clean pass
    assert not bool(task._passed[1]) and bool(task._crashed[1])  # off-window: collide


def test_race_obs_is_gate_invariant():
    """The same RELATIVE pose yields the SAME obs whatever the gate's world placement.

    The 1.7->full-laps lever (HANDOFF): rotating obs into the target-gate frame means
    one learned approach transfers to every gate. Pin it: rotate + translate the whole
    course (gates AND craft) and the 16-d obs must not change.
    """
    psi = 0.7  # global course rotation about ENU z
    shift = torch.tensor([5.0, -3.0, 0.2])
    gates_a = torch.tensor([[2.0, 0.0, 1.5], [4.0, 2.0, 1.5]])
    yaws_a = (0.0, 1.5707963)
    c, s = torch.cos(torch.tensor(psi)), torch.sin(torch.tensor(psi))
    rz = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    gates_b = gates_a @ rz.T + shift
    yaws_b = tuple(y + psi for y in yaws_a)

    pos_a = torch.tensor([[1.0, 0.3, 1.2]])
    vel_a = torch.tensor([[0.5, -0.2, 0.1]])
    rpy_a = torch.tensor([[0.05, -0.08, 0.4]])
    omega = torch.tensor([[0.1, 0.2, -0.3]])  # body rates: invariant under world yaw

    def _obs(gate_pos, gate_yaw, pos, rpy):
        task = RaceTask(
            num_envs=1,
            device="cpu",
            gate_pos=tuple(tuple(g) for g in gate_pos.tolist()),
            gate_yaw=gate_yaw,
        )
        vel = vel_a if rpy is rpy_a else vel_a @ rz.T
        state = State(
            position=pos,
            attitude=so3.euler_to_quat(rpy),
            linear_velocity=vel,
            angular_velocity=omega,
            linear_acceleration=torch.zeros(1, 3),
        )
        return task.observation(state)

    obs_a = _obs(gates_a, yaws_a, pos_a, rpy_a)
    rpy_b = rpy_a + torch.tensor([0.0, 0.0, psi])  # ZYX: world yaw adds to heading
    obs_b = _obs(gates_b, yaws_b, pos_a @ rz.T + shift, rpy_b)
    assert torch.allclose(obs_a, obs_b, atol=1e-5), (obs_a - obs_b).abs().max()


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


def test_figure8_track_matches_idr_geometry():
    """The NED->ENU port of IDR's figure-8 is pinned by IDR's own start_pos.

    IDR documents its start as "1 m behind gate 0" (NED [1.5, -2.5, -1.5]); under the
    conversion that must equal gate0 - dist_back * normal0 exactly -- the same
    spawn-behind-the-gate rule RaceTask uses. Also: 8 gates, both crossing gates at
    the origin, and a straight flight along gate 0's normal counts as a pass.
    """
    task = RaceTask(
        num_envs=1, device="cpu", gate_pos=FIGURE8_GATE_POS, gate_yaw=FIGURE8_GATE_YAW
    )
    assert task.gate_positions.shape == (8, 3)
    assert torch.allclose(task.gate_positions[1], task.gate_positions[5])  # crossing
    # IDR start_pos NED [1.5, -2.5, -1.5] -> ENU [-2.5, 1.5, 1.5]
    idr_start_enu = torch.tensor([-2.5, 1.5, 1.5])
    spawn0 = task.gate_positions[0] - task._dist_back * task._gate_normal[0]
    assert torch.allclose(spawn0, idr_start_enu, atol=1e-6)
    # fly straight through gate 0 along its normal: a clean pass, target advances
    task.pre_step(_state_at(spawn0[None].clone()))
    task.post_step(
        _state_at((task.gate_positions[0] + 0.2 * task._gate_normal[0])[None])
    )
    assert bool(task._passed[0]) and int(task.target_gate[0]) == 1
