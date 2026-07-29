import numpy as np

from geometric_ppo.env import ResidualGeometricEnv
from paper_sim import controller as baseline_controller
from paper_sim import dynamics as nominal_dynamics
from paper_sim.trajectories import circle_trajectory


def test_reset_is_seeded_and_domain_is_within_bounds():
    env = ResidualGeometricEnv(episode_seconds=0.1)
    obs_a, info_a = env.reset(seed=11)
    obs_b, info_b = env.reset(seed=11)
    np.testing.assert_array_equal(obs_a, obs_b)
    assert info_a["mass_scale"] == info_b["mass_scale"]
    np.testing.assert_array_equal(info_a["inertia_scale"], info_b["inertia_scale"])
    assert 0.9 <= info_a["mass_scale"] <= 1.1
    assert np.all((0.9 <= info_a["inertia_scale"]) & (info_a["inertia_scale"] <= 1.1))


def test_zero_action_runs_nominal_controller_without_disturbance():
    env = ResidualGeometricEnv(episode_seconds=0.1)
    obs, _ = env.reset(seed=3)
    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(np.zeros(6, dtype=np.float32))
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
