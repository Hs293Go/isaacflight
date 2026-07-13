"""Kernel unit tests -- torch-only, no sim boot.

Covers the import boundary (the kernel must NOT pull isaaclab/isaacsim), the frame
conversions, the control allocation, the State NED accessors, and the HoverTask.
Run: env -u PYTHONPATH uv run --directory . pytest -q tests/test_kernel.py
"""

import math
import sys

import torch

import isaacflight
from isaacflight import (
    Quadrotor,
    conversions,
    so3,
)
from isaacflight.motor import InstantMotor, LaggedMotor
from isaacflight.state import State
from isaacflight.tasks import HoverTask, RaceTask

# A simple 4-rotor test airframe, decoupled from the real conf/airframe/*.yaml specs.
_TEST_GEOM = {
    "rotor_x": (-0.1, 0.1, -0.1, 0.1),
    "rotor_y": (-0.08, -0.08, 0.08, 0.08),
    "yaw_signs": (-1.0, 1.0, 1.0, -1.0),
    "kappa": 0.0157,
}


def test_kernel_imports_without_isaac():
    """The kernel is torch-native: importing it must not boot Isaac Lab / Isaac Sim."""
    assert "isaaclab" not in sys.modules
    assert "isaacsim" not in sys.modules
    # the public surface is present
    for name in ("Vehicle", "Task", "State", "Actuation", "PayloadCfg", "WindField"):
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
    from isaacflight.tasks import PayloadTrackTask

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

    from isaacflight.tasks import PayloadTrackTask

    task = PayloadTrackTask(num_envs=1, device="cpu")
    bare = _state_at(torch.zeros(1, 3))  # no payload fields
    with pytest.raises(ValueError, match="slung rig"):
        task.observation(bare)


def test_payload_track_spawn_puts_the_payload_on_the_ring():
    """initial_state: drone L above ref -> the hanging payload lands ON the ring."""
    from isaacflight.tasks import PayloadTrackTask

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
    from isaacflight.tasks import PayloadTrackTask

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


def test_quadrotor_linear_motor_and_twr():
    """Quadrotor + InstantMotor: linear curve, no reaction, ~4:1 TWR; force-at-links."""
    quad = Quadrotor(**_TEST_GEOM, motor=InstantMotor(4.6))
    a = torch.tensor([[-1.0, -1, -1, -1], [1.0, 1, 1, 1], [0.0, 0, 0, 0]])
    thrust, reaction = quad._motor.step(a, 0.01)
    assert reaction is None  # InstantMotor models no dW reaction
    assert torch.allclose(thrust[0], torch.zeros(4), atol=1e-6)  # -1 -> 0
    assert torch.allclose(thrust[1], torch.full((4,), 4.6), atol=1e-6)  # +1 -> max
    assert torch.allclose(thrust[2], torch.full((4,), 2.3), atol=1e-6)  # 0 -> half
    assert 3.5 < quad.thrust_to_weight(0.4724) < 4.5  # ~4:1 TWR at 0.472 kg
    # force-at-links primitive: per-rotor thrust + yaw couple (no manual r x F mixing)
    th, yaw = quad.thrusts(torch.zeros(2, 4), 0.01)  # action 0 -> 2.3 N/rotor
    assert torch.allclose(th, torch.full((2, 4), 2.3), atol=1e-4)
    assert torch.allclose(yaw, torch.zeros(2), atol=1e-6)  # symmetric -> 0 yaw couple


def test_quadrotor_classical_motor_lag_and_dw_reaction():
    """Quadrotor + LaggedMotor: motor lag + the OQCRL dW yaw reaction (one airframe)."""
    q = Quadrotor(**_TEST_GEOM, motor=LaggedMotor(4.6, 2, 4, "cpu"))
    dt = 0.01
    # hover (action 0, w=0.5): per-rotor thrust 4.6*0.25, symmetric -> 0 yaw couple
    th, yaw = q.thrusts(torch.zeros(2, 4), dt)
    assert torch.allclose(th, torch.full((2, 4), 4.6 * 0.25), atol=1e-4)
    assert torch.allclose(yaw, torch.zeros(2), atol=1e-5)
    # full-throttle: the motor LAGS (w climbs 0.5 -> ~0.67, not instantly to 1.0)
    q.reset()
    q.thrusts(torch.ones(2, 4), dt)
    assert (q._motor._w > 0.5).all() and (q._motor._w < 0.9).all()
    # differential throttle -> a nonzero dW yaw couple (PhysX adds r x F)
    q.reset()
    _, yaw2 = q.thrusts(torch.tensor([[1.0, -1.0, -1.0, 1.0]]).expand(2, 4), dt)
    assert yaw2.abs().min() > 1e-3


def test_airframe_config_loads_and_builds():
    """conf/airframe/*.yaml -> AirframeCfg -> Quadrotor (data-driven airframe)."""
    from isaacflight.airframe import build_quadrotor, load_airframe

    af = load_airframe("sourceone_racer")
    assert af.usd.endswith("racer.usd")
    assert af.motor.kind == "instant" and abs(af.motor.max_thrust - 4.6) < 1e-9
    quad = build_quadrotor(af, num_envs=1, device="cpu")
    rx, _ = quad.rotor_offsets
    want = torch.tensor([-0.1008, 0.1008, -0.1008, 0.1008])
    assert torch.allclose(rx, want, atol=1e-6)
    # a twr-only motor spec derives max_thrust from the (USD) mass
    iris = load_airframe("iris")
    assert abs(iris.motor.twr - 2.0) < 1e-9 and iris.motor.max_thrust is None
    qi = build_quadrotor(iris, 1, "cpu", mass=1.5)
    assert abs(qi._motor.max_thrust - 2.0 * 1.5 * 9.81 / 4) < 1e-4


def test_figure8_track_matches_idr_geometry():
    """The NED->ENU port of IDR's figure-8 is pinned by IDR's own start_pos.

    IDR documents its start as "1 m behind gate 0" (NED [1.5, -2.5, -1.5]); under the
    conversion that must equal gate0 - dist_back * normal0 exactly -- the same
    spawn-behind-the-gate rule RaceTask uses. Also: 8 gates, both crossing gates at
    the origin, and a straight flight along gate 0's normal counts as a pass.
    """
    from isaacflight.tasks import FIGURE8_GATE_POS, FIGURE8_GATE_YAW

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


def test_airframe_usd_resolves_to_vendored_asset():
    """Specs + assets ship INSIDE the package: no repo checkout or sibling needed."""
    from pathlib import Path

    import isaacflight
    from isaacflight.airframe import load_airframe

    pkg = Path(isaacflight.__file__).resolve().parent
    for name in ("sourceone_racer", "iris"):
        usd = Path(load_airframe(name).usd)
        assert usd.is_absolute() and usd.exists(), f"{name}: missing USD {usd}"
        assert pkg in usd.parents, f"{name}: USD not packaged: {usd}"


def test_airframe_and_asset_errors_name_the_alternatives():
    """A typo'd airframe/asset fails fast, listing what IS available."""
    import pytest

    from isaacflight.airframe import load_airframe
    from isaacflight.assets import asset_path

    with pytest.raises(FileNotFoundError, match="sourceone_racer"):
        load_airframe("sourceone_race")  # typo'd name -> the known list names it
    with pytest.raises(FileNotFoundError, match=r"racer\.usd"):
        asset_path("racerr.usd")


def test_body_drag_opposes_velocity_and_wires_through_the_spec():
    """Drag is zero at rest, opposes v per-axis, and builds from the airframe spec."""
    from isaacflight.airframe import AirframeCfg, DragCfg, MotorCfg, build_quadrotor
    from isaacflight.quadrotor import BodyDrag

    drag = BodyDrag(linear=(0.3, 0.3, 0.4), quadratic=(0.02, 0.02, 0.0))
    assert torch.allclose(drag.force(torch.zeros(2, 3)), torch.zeros(2, 3))
    v = torch.tensor([[2.0, -1.0, 0.5]])
    f = drag.force(v)
    assert (f * v <= 0).all()  # every component opposes the motion
    want_x = -(0.3 + 0.02 * 2.0) * 2.0  # -(c1 + c2*|v|) * v, x-axis
    assert abs(float(f[0, 0]) - want_x) < 1e-6

    cfg = AirframeCfg(
        usd="racer.usd",
        rotor_x=[-0.1, 0.1, -0.1, 0.1],
        rotor_y=[-0.08, -0.08, 0.08, 0.08],
        yaw_signs=[-1.0, 1.0, 1.0, -1.0],
        motor=MotorCfg(max_thrust=4.6),
        drag=DragCfg(linear=[0.3, 0.3, 0.4]),
    )
    quad = build_quadrotor(cfg, num_envs=1, device="cpu")
    assert quad.has_drag
    assert (quad.drag_force(v) * v <= 0).all()
    # the all-zeros default spec builds WITHOUT a drag model (no-op preserved)
    cfg.drag = DragCfg()
    assert not build_quadrotor(cfg, 1, "cpu").has_drag


def test_motor_dr_randomizes_per_env_within_bands():
    """randomize() resamples ONLY the given envs, inside the band; obs sees it."""
    from isaacflight.motor import InstantMotor, LaggedMotor, MotorDRConfig

    gen = torch.Generator().manual_seed(0)
    m = LaggedMotor(4.6, num_envs=8, n_rotors=4, device="cpu")
    nominal = m.step(torch.zeros(8, 4), dt=10.0)[0].clone()  # settled: w -> 0.5
    m.reset()

    cfg = MotorDRConfig(max_thrust=0.2, tau=0.3)
    m.randomize(torch.arange(4), cfg, gen)  # envs 0-3 only
    intr = m.intrinsics
    assert intr.shape == (8, 2)
    assert (intr[4:] - 1.0).abs().max() < 1e-12  # untouched envs stay nominal
    assert (intr[:4, 0] - 1.0).abs().max() <= 0.2 + 1e-6
    assert (intr[:4, 1] - 1.0).abs().max() <= 0.3 + 1e-6
    assert (intr[:4] - 1.0).abs().max() > 1e-6  # actually resampled
    scaled = m.step(torch.zeros(8, 4), dt=10.0)[0]
    assert torch.allclose(scaled[:4], nominal[:4] * intr[:4, :1], atol=1e-5)
    assert torch.allclose(scaled[4:], nominal[4:], atol=1e-5)

    inst = InstantMotor(4.6, num_envs=2, device="cpu")
    inst.randomize(None, MotorDRConfig(max_thrust=0.1), gen)
    full = inst.step(torch.ones(2, 4), dt=0.01)[0]
    assert torch.allclose(full, 4.6 * inst.intrinsics, atol=1e-5)

    bare = InstantMotor(4.6)  # built without a batch: DR must refuse loudly
    import pytest

    with pytest.raises(ValueError, match="num_envs"):
        bare.randomize(None, cfg)


def test_motor_dr_tau_band_changes_lag_rate():
    """A larger tau scale lags harder: less spin gained in one step."""
    from isaacflight.motor import LaggedMotor, MotorDRConfig

    m = LaggedMotor(4.6, num_envs=2, n_rotors=1, device="cpu")
    m._tau_scale = torch.tensor([[1.0], [2.0]])  # env1: twice the time constant
    _ = MotorDRConfig  # (scales set directly for a deterministic check)
    thrust = m.step(torch.ones(2, 1), dt=0.01)[0]
    assert float(thrust[1]) < float(thrust[0])  # slower env gained less thrust


def test_resolve_usd_bare_vendored_vs_explicit_path(tmp_path):
    """Bare filename -> vendored asset; an explicit relative/absolute path -> as-is."""
    import pytest

    from isaacflight.airframe import resolve_usd
    from isaacflight.assets import asset_path

    # bare filename routes to the packaged assets
    assert resolve_usd("racer.usd") == str(asset_path("racer.usd"))
    # an explicit path (here absolute) that exists is returned resolved, NOT forced
    # into the package -- a user's own craft outside isaacflight/assets still works
    custom = tmp_path / "mycraft.usd"
    custom.write_bytes(b"x")
    assert resolve_usd(str(custom)) == str(custom.resolve())
    # a relative path with a directory part is a real path, not a vendored lookup
    rel = tmp_path / "robots" / "c.usd"
    rel.parent.mkdir()
    rel.write_bytes(b"x")
    assert resolve_usd(str(rel)) == str(rel.resolve())
    # missing meshes fail fast either way
    with pytest.raises(FileNotFoundError, match=r"racerr\.usd"):
        resolve_usd("racerr.usd")  # bare, not vendored
    with pytest.raises(FileNotFoundError, match="not found"):
        resolve_usd(str(tmp_path / "sub" / "missing.usd"))  # explicit, absent
