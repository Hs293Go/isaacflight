from geometric_ppo.disturbance_env import DisturbanceGatedGeometricEnv
from geometric_ppo.env import ResidualGeometricEnv
from geometric_ppo.estimated_disturbance_env import EstimatedDisturbanceGatedEnv
from geometric_ppo.physical_channel_env import PhysicalChannelGatedEnv
from geometric_ppo.physical_disturbance_env import PhysicalDisturbanceGatedEnv
import numpy as np
from paper_sim import (
    controller as baseline_controller,
    dynamics as nominal_dynamics,
    nonreduced_attitude,
    params as P,
    ude_estimator,
)
from paper_sim.trajectories import circle_trajectory


def test_reset_is_seeded_and_domain_is_within_bounds():
    env = ResidualGeometricEnv(episode_seconds=0.1)
    obs_a, info_a = env.reset(seed=11)
    obs_b, info_b = env.reset(seed=11)
    np.testing.assert_array_equal(obs_a, obs_b)
    assert info_a["mass_scale"] == info_b["mass_scale"]
    np.testing.assert_array_equal(info_a["inertia_scale"], info_b["inertia_scale"])
    assert 0.9 <= info_a["mass_scale"] <= 1.1
    assert np.all((info_a["inertia_scale"] >= 0.9) & (info_a["inertia_scale"] <= 1.1))


def test_zero_action_runs_nominal_controller_without_disturbance():
    env = ResidualGeometricEnv(episode_seconds=0.1)
    obs, _ = env.reset(seed=3)
    for _ in range(5):
        action = np.zeros(6, dtype=np.float32)
        obs, reward, terminated, truncated, info = env.step(action)
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        assert abs(reward) < 1e-12
        assert not terminated
    assert truncated
    assert info["position_error"] < 0.2


def test_action_is_clipped_and_randomized_dynamics_remain_finite():
    env = ResidualGeometricEnv(episode_seconds=0.2)
    env.reset(seed=8)
    obs, reward, terminated, _, _ = env.step(np.full(6, 10.0, dtype=np.float32))
    assert env.observation_space.contains(obs)
    assert np.isfinite(reward)
    assert not terminated


def test_action_filter_limits_the_first_applied_residual():
    env = ResidualGeometricEnv(
        episode_seconds=0.1,
        action_filter_tau=0.1,
        randomize_phase=False,
    )
    env.reset(seed=4)
    env.step(np.ones(6, dtype=np.float32))
    expected = 1.0 - np.exp(-env.control_dt / env.action_filter_tau)
    np.testing.assert_allclose(env.previous_action, expected)


def test_random_phase_keeps_initial_reference_position_at_origin():
    env = ResidualGeometricEnv(episode_seconds=0.1, randomize_phase=True)
    env.reset(seed=9)
    assert env.trajectory_phase != 0.0
    np.testing.assert_allclose(env._trajectory()["x_p_d"], np.zeros(3), atol=1e-12)


def test_baseline_relative_reward_reports_tracking_improvement():
    env = ResidualGeometricEnv(episode_seconds=0.1, reward_mode="baseline_relative")
    env.reset(seed=12)
    _, reward, _, _, info = env.step(np.full(6, 0.2, dtype=np.float32))
    expected = (
        info["tracking_improvement"]
        - info["cost_action"]
        - info["cost_action_rate"]
    )
    assert np.isclose(reward, expected)


def test_action_cost_weights_linear_and_angular_independently():
    env = ResidualGeometricEnv(episode_seconds=0.1, reward_mode="absolute")
    env.reset(seed=6)
    linear_action = np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
    _, _, _, _, linear_info = env.step(linear_action)

    env.reset(seed=6)
    angular_action = np.array([0.0, 0.0, 0.0, 0.4, 0.0, 0.0], dtype=np.float32)
    _, _, _, _, angular_info = env.step(angular_action)

    assert angular_info["cost_action"] > linear_info["cost_action"]
    assert np.isclose(
        angular_info["cost_action"] / linear_info["cost_action"],
        env.weights.action_angular / env.weights.action_linear,
    )


def test_zero_uncertainty_plant_matches_nominal_dynamics():
    env = ResidualGeometricEnv(episode_seconds=0.1, uncertainty=0.0)
    env.reset(seed=5)
    u, _, _ = baseline_controller.compute_control(
        env.state,
        circle_trajectory(0.0),
        env.controller_state,
        env.control_dt,
    )
    randomized = env._randomized_deriv(env.state, u)
    nominal = nominal_dynamics.deriv(env.state, u)
    for key in nominal:
        np.testing.assert_allclose(randomized[key], nominal[key], atol=1e-12)


def test_dj_minimum_action_exactly_matches_uncompensated_geometric_baseline():
    env = DisturbanceGatedGeometricEnv(
        episode_seconds=0.2,
        uncertainty=0.0,
        measurement_noise_std=0.0,
        measurement_dropout_probability=0.0,
    )
    env.reset(seed=21)
    for _ in range(10):
        obs, reward, terminated, truncated, _ = env.step(
            -np.ones(env.action_space.shape, dtype=np.float32)
        )
        assert env.observation_space.contains(obs)
        assert abs(reward) < 1e-12
        assert not terminated
    assert truncated
    for key in env.state:
        np.testing.assert_allclose(env.state[key], env.baseline_state[key], atol=1e-12)


def test_dj_filter_is_bounded_rate_limited_and_holds_on_dropout():
    env = DisturbanceGatedGeometricEnv(
        episode_seconds=0.1,
        uncertainty=0.0,
        measurement_noise_std=0.0,
        measurement_dropout_probability=0.0,
        disturbance_rate_limit=0.1,
    )
    env.reset(seed=22)
    env._update_disturbance_measurement()
    filtered_norm = np.max(np.linalg.norm(env.d_filtered_j, axis=1))
    assert filtered_norm <= 0.1 * env.control_dt + 1e-12

    held = env.d_filtered_j.copy()
    env.measurement_dropout_probability = 1.0
    env._update_disturbance_measurement()
    np.testing.assert_array_equal(env.d_filtered_j, held)
    assert env.measurement_valid == 0.0


def test_dj_full_clean_compensation_reduces_constant_disturbance_effect():
    env = DisturbanceGatedGeometricEnv(
        episode_seconds=2.0,
        uncertainty=0.0,
        measurement_noise_std=0.0,
        measurement_dropout_probability=0.0,
        disturbance_filter_tau=0.02,
        disturbance_rate_limit=100.0,
        max_compensation_fraction=1.0,
        compensation_ramp_seconds=0.0,
    )
    env.reset(seed=23)
    for _ in range(env.max_steps):
        _, _, terminated, _, _ = env.step(np.ones(P.N, dtype=np.float32))
        assert not terminated
    compensated_error = np.linalg.norm(env.state["l"] - np.asarray(P.l0_j))
    baseline_error = np.linalg.norm(env.baseline_state["l"] - np.asarray(P.l0_j))
    assert compensated_error < baseline_error


def test_ude_estimate_is_zero_for_zero_velocity_and_integrator_state():
    state = nominal_dynamics.initial_state()
    estimate = ude_estimator.estimate(state, ude_estimator.initial_state(), gain=0.5)
    np.testing.assert_array_equal(estimate["d_j"], np.zeros((P.N, 3)))
    np.testing.assert_array_equal(estimate["d_p"], np.zeros(3))
    np.testing.assert_array_equal(estimate["d_r"], np.zeros(3))


def test_ude_sensor_delay_is_causal_and_minimum_action_preserves_fallback():
    env = EstimatedDisturbanceGatedEnv(
        episode_seconds=0.2,
        uncertainty=0.0,
        sensor_delay_seconds=0.04,
        measurement_dropout_probability=0.0,
        payload_velocity_noise_std=0.0,
        angular_rate_noise_std=0.0,
        cable_rate_noise_std=0.0,
        length_rate_noise_std=0.0,
    )
    env.reset(seed=30)
    fallback = -np.ones(P.N, dtype=np.float32)
    assert env.measurement_valid == 0.0
    for expected_valid in [0.0, 0.0, 1.0]:
        env.step(fallback)
        assert env.measurement_valid == expected_valid
        for key in env.state:
            np.testing.assert_allclose(
                env.state[key], env.baseline_state[key], atol=1e-12
            )


def test_ude_estimate_remains_bounded_with_delay_noise_and_dropouts():
    env = EstimatedDisturbanceGatedEnv(
        episode_seconds=2.0,
        sensor_delay_seconds=0.04,
        measurement_dropout_probability=0.10,
    )
    env.reset(seed=31)
    for _ in range(env.max_steps):
        obs, reward, terminated, _, _ = env.step(np.zeros(P.N, dtype=np.float32))
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        assert not terminated
        filtered_norm = np.linalg.norm(env.d_filtered_j, axis=1)
        assert np.max(filtered_norm) <= env.disturbance_limit + 1e-12


def test_nonreduced_state_round_trip_preserves_reduced_initial_state():
    reduced = nominal_dynamics.initial_state()
    reduced["omega_p"] = np.array([0.02, -0.03, 0.01])
    physical = nonreduced_attitude.from_reduced(reduced)
    reconstructed = nonreduced_attitude.reduced_view(physical)
    for key in reduced:
        np.testing.assert_allclose(reconstructed[key], reduced[key], atol=1e-12)


def test_physical_realization_produces_finite_lift_and_attitude_commands():
    reduced = nominal_dynamics.initial_state()
    state = nonreduced_attitude.from_reduced(reduced)
    control, _, _ = baseline_controller.compute_control(
        reduced,
        circle_trajectory(0.0),
        baseline_controller.initial_controller_state(),
        0.02,
    )
    torque, _, info = nonreduced_attitude.inner_control(
        state,
        control,
        nonreduced_attitude.initial_reference_states(),
        0.02,
    )
    assert np.all(np.isfinite(torque))
    assert np.all(np.isfinite(info["lift_command"]))
    assert np.all(info["attitude_error"] >= 0.0)


def test_physical_ude_minimum_action_preserves_geometric_fallback():
    env = PhysicalDisturbanceGatedEnv(
        episode_seconds=0.2,
        uncertainty=0.0,
        sensor_delay_seconds=0.04,
        measurement_dropout_probability=0.0,
        payload_velocity_noise_std=0.0,
        angular_rate_noise_std=0.0,
        cable_rate_noise_std=0.0,
        length_rate_noise_std=0.0,
    )
    env.reset(seed=32)
    fallback = -np.ones(P.N, dtype=np.float32)
    for _ in range(env.max_steps):
        obs, reward, terminated, _, info = env.step(fallback)
        assert env.observation_space.contains(obs)
        assert np.isfinite(reward)
        assert not terminated
        assert info["uav_attitude_error_max"] < 1.8
    assert np.allclose(env.state["x_p"], env.baseline_state["x_p"])


def test_physical_channel_gates_separate_swing_and_length_compensation():
    env = PhysicalChannelGatedEnv(episode_seconds=0.1, uncertainty=0.0)
    env.reset(seed=33)
    env.d_filtered_j[:] = np.array([0.1, -0.05, 0.08])
    control = {
        "z_c": np.zeros((P.N, 2)),
        "f_par_c": np.zeros(P.N),
        "tau": np.ones(P.N),
    }
    transverse = env._compensate(
        control, np.concatenate([np.ones(P.N), np.zeros(P.N)])
    )
    parallel = env._compensate(
        control, np.concatenate([np.zeros(P.N), np.ones(P.N)])
    )
    assert np.any(transverse["z_c"] != 0.0)
    np.testing.assert_array_equal(transverse["f_par_c"], np.zeros(P.N))
    np.testing.assert_array_equal(parallel["z_c"], np.zeros((P.N, 2)))
    assert np.any(parallel["f_par_c"] != 0.0)


def test_physical_channel_minimum_action_preserves_fallback():
    env = PhysicalChannelGatedEnv(
        episode_seconds=0.2,
        uncertainty=0.0,
        measurement_dropout_probability=0.0,
    )
    env.reset(seed=34)
    fallback = -np.ones(2 * P.N, dtype=np.float32)
    for _ in range(env.max_steps):
        obs, _, terminated, _, _ = env.step(fallback)
        assert env.observation_space.contains(obs)
        assert not terminated
    for key in env.state:
        np.testing.assert_allclose(env.state[key], env.baseline_state[key])


def test_physical_channel_zero_action_is_safe_centered_fallback():
    env = PhysicalChannelGatedEnv(episode_seconds=0.1, uncertainty=0.0)
    env.reset(seed=35)
    gate = env._gate_from_action(np.zeros(2 * P.N), ramp=1.0)
    np.testing.assert_array_equal(gate, np.zeros(2 * P.N))
    positive = np.zeros(2 * P.N)
    positive[0] = 0.4
    gate = env._gate_from_action(positive, ramp=1.0)
    assert gate[0] == 0.4 * env.max_compensation_fraction
    np.testing.assert_array_equal(gate[1:], np.zeros(2 * P.N - 1))
