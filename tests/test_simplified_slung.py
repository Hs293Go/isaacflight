"""Torch-only tests for the downstream analytical slung-load prototype."""

import importlib.util
from pathlib import Path
import sys

import torch

_DIR = Path(__file__).parents[1] / "getting-started" / "rl" / "simplified_slung"
sys.path.insert(0, str(_DIR))
_SPEC = importlib.util.spec_from_file_location(
    "simplified_dynamics", _DIR / "dynamics.py"
)
assert _SPEC is not None and _SPEC.loader is not None
_DYN = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = _DYN
_SPEC.loader.exec_module(_DYN)


def test_reference_derivatives_are_consistent():
    cfg = _DYN.ModelCfg()
    phase = torch.tensor([0.3, 2.0])
    eps = 1e-4
    a = _DYN.reference(phase, cfg)
    b = _DYN.reference(phase + eps, cfg)
    w = 2.0 * torch.pi / cfg.lap_s
    assert torch.allclose((b.position - a.position) / (eps / w), a.velocity, atol=2e-3)
    assert torch.allclose((b.length - a.length) / (eps / w), a.length_rate, atol=2e-3)


def test_tilted_figure8_reference_derivatives_are_consistent():
    cfg = _DYN.ModelCfg(trajectory="tilted_figure8")
    phase = torch.tensor([0.3, 2.0])
    eps = 1e-4
    a = _DYN.reference(phase, cfg)
    b = _DYN.reference(phase + eps, cfg)
    w = 2.0 * torch.pi / cfg.lap_s
    dt = eps / w
    assert torch.allclose((b.position - a.position) / dt, a.velocity, atol=2e-3)
    assert torch.allclose((b.velocity - a.velocity) / dt, a.acceleration, atol=3e-3)
    assert torch.allclose((b.length - a.length) / dt, a.length_rate, atol=2e-3)
    assert torch.allclose(
        (b.length_rate - a.length_rate) / dt,
        a.length_acceleration,
        atol=3e-3,
    )


def test_tilted_figure8_length_reference_keeps_nominal_drone_level():
    cfg = _DYN.ModelCfg(trajectory="tilted_figure8")
    phase = torch.linspace(0.0, 2.0 * torch.pi, 101)
    ref = _DYN.reference(phase, cfg)
    gravity_up = ref.acceleration.new_tensor([0.0, 0.0, cfg.gravity])
    required = ref.acceleration + gravity_up
    direction = required / required.norm(dim=-1, keepdim=True)
    drone_altitude = ref.position[:, 2] + ref.length * direction[:, 2]
    expected = torch.full_like(drone_altitude, cfg.altitude + cfg.length_nominal)
    assert torch.allclose(drone_altitude, expected, atol=1e-6)
    assert bool((ref.length > cfg.length_min).all())
    assert bool((ref.length < cfg.length_max).all())


def test_cbf_filter_enforces_angle_and_z_constraints():
    cfg = _DYN.ModelCfg()
    r = torch.tensor([[0.64, 0.0], [0.2, 0.1], [0.0, 0.0]])
    v = torch.tensor([[0.5, 0.0], [0.0, 0.0], [0.0, 0.0]])
    nominal = torch.tensor([[8.0, 2.0], [20.0, 0.0], [20.0, 0.0]])
    safe, intervention, _ = _DYN.filter_z_cbf(r, v, nominal, cfg)
    h = cfg.cbf_radius**2 - r.square().sum(dim=-1)
    rhs = (
        -v.square().sum(dim=-1)
        - (cfg.cbf_k1 + cfg.cbf_k2) * (r * v).sum(dim=-1)
        + 0.5 * cfg.cbf_k1 * cfg.cbf_k2 * h
    )
    assert bool((safe.norm(dim=-1) <= cfg.z_max + 1e-5).all())
    assert bool(((r * safe).sum(dim=-1) <= rhs + 1e-5).all())
    assert intervention[0] > 0.0 and intervention[1] > 0.0


def test_length_pd_l1_rejects_constant_matched_disturbance():
    cfg = _DYN.ModelCfg(dt=0.01)
    ctl = _DYN.LengthPdL1(1, torch.device("cpu"), cfg)
    phase = torch.zeros(1)
    ref = _DYN.reference(phase, cfg)
    length = ref.length.clone()
    rate = ref.length_rate.clone()
    ctl.reset(torch.tensor([0]), rate)
    disturbance = torch.tensor([0.4])
    for _ in range(500):
        cmd = ctl.command(length, rate, ref)
        rate += cfg.dt * (cmd + disturbance)
        length += cfg.dt * rate
    assert abs(float(length - ref.length)) < 0.03
    assert abs(float(ctl.d_filtered - disturbance)) < 0.08


def test_full_system_hover_equilibrium():
    cfg = _DYN.ModelCfg()
    n = 4
    r = torch.zeros(n, 2)
    r_dot = torch.zeros_like(r)
    length = torch.ones(n)
    length_rate = torch.zeros(n)
    ratio = (cfg.payload_mass + cfg.drone_mass) / cfg.drone_mass
    lift = torch.zeros(n, 3)
    lift[:, 2] = ratio * cfg.gravity
    tension = torch.full((n,), cfg.gravity)
    r_acc, l_acc, p_acc, _ = _DYN.full_accelerations(
        r, r_dot, length, length_rate, lift, tension, cfg
    )
    assert torch.allclose(r_acc, torch.zeros_like(r_acc), atol=1e-6)
    assert torch.allclose(l_acc, torch.zeros_like(l_acc), atol=1e-6)
    assert torch.allclose(p_acc, torch.zeros_like(p_acc), atol=1e-6)


def test_full_environment_enforces_applied_hover_relative_bounds():
    from full_env import FullSlungEnv

    cfg = _DYN.ModelCfg()
    env = FullSlungEnv(32, "cpu", cfg)
    actions = 4.0 * torch.randn(32, 4)
    _obs, _reward, _done, extras = env.step(actions)
    hover_f = (cfg.payload_mass + cfg.drone_mass) / cfg.drone_mass * cfg.gravity
    lift = extras["lift_specific"]
    tension = extras["tension_specific"]
    xy_limit = cfg.force_variation_xy * hover_f
    assert bool((lift[:, :2].abs() <= xy_limit + 1e-6).all())
    assert bool(
        (
            (lift[:, 2] >= (1.0 - cfg.force_variation_z) * hover_f - 1e-6)
            & (lift[:, 2] <= (1.0 + cfg.force_variation_z) * hover_f + 1e-6)
        ).all()
    )
    assert bool(
        (
            (tension >= (1.0 - cfg.tension_variation) * cfg.gravity - 1e-6)
            & (tension <= (1.0 + cfg.tension_variation) * cfg.gravity + 1e-6)
        ).all()
    )


def test_muav_hover_reference_is_an_equilibrium():
    muav_spec = importlib.util.spec_from_file_location(
        "muav_dynamics", _DIR / "muav_dynamics.py"
    )
    assert muav_spec is not None and muav_spec.loader is not None
    muav = importlib.util.module_from_spec(muav_spec)
    sys.modules[muav_spec.name] = muav
    muav_spec.loader.exec_module(muav)

    cfg = muav.MuavModelCfg(trajectory="hover")
    t = torch.zeros(8)
    ref = muav.reference(t, cfg)
    deriv = muav.dynamics(ref.state, ref.control, cfg)
    assert torch.allclose(
        deriv["cable_velocity_dot"],
        torch.zeros_like(deriv["cable_velocity_dot"]),
        atol=1e-6,
    )
    assert torch.allclose(
        deriv["payload_velocity_dot"],
        torch.zeros_like(deriv["payload_velocity_dot"]),
        atol=1e-6,
    )
    assert torch.allclose(
        deriv["payload_omega_dot"],
        torch.zeros_like(deriv["payload_omega_dot"]),
        atol=1e-6,
    )


def test_muav_reference_respects_ccm_circle_convention():
    muav_spec = importlib.util.spec_from_file_location(
        "muav_dynamics_circle", _DIR / "muav_dynamics.py"
    )
    assert muav_spec is not None and muav_spec.loader is not None
    muav = importlib.util.module_from_spec(muav_spec)
    sys.modules[muav_spec.name] = muav
    muav_spec.loader.exec_module(muav)

    cfg = muav.MuavModelCfg(trajectory="circular")
    ref = muav.reference(torch.tensor([0.0]), cfg)
    st = muav.unpack_state(ref.state)
    ctrl = muav.unpack_control(ref.control)
    assert torch.allclose(
        st["payload_position"][0],
        torch.tensor([cfg.radius, 0.0, 0.0]),
        atol=1e-6,
    )
    assert torch.allclose(
        st["rotation"][0],
        torch.eye(3),
        atol=1e-6,
    )
    assert bool((ctrl["tension_specific"] > 0.0).all())


def test_muav_env_step_stays_finite_at_zero_action():
    muav_env_spec = importlib.util.spec_from_file_location(
        "muav_env", _DIR / "muav_env.py"
    )
    assert muav_env_spec is not None and muav_env_spec.loader is not None
    muav_env = importlib.util.module_from_spec(muav_env_spec)
    sys.modules[muav_env_spec.name] = muav_env
    muav_env_spec.loader.exec_module(muav_env)

    muav_dyn_spec = importlib.util.spec_from_file_location(
        "muav_dynamics_env", _DIR / "muav_dynamics.py"
    )
    assert muav_dyn_spec is not None and muav_dyn_spec.loader is not None
    muav_dyn = importlib.util.module_from_spec(muav_dyn_spec)
    sys.modules[muav_dyn_spec.name] = muav_dyn
    muav_dyn_spec.loader.exec_module(muav_dyn)

    env = muav_env.MuavSlungEnv(16, "cpu", muav_dyn.MuavModelCfg())
    obs, reward, done, extras = env.step(torch.zeros(16, 9))
    assert obs["policy"].shape[0] == 16
    assert torch.isfinite(reward).all()
    assert torch.isfinite(extras["payload_err"]).all()
    assert not bool(done.all())


def test_muav_policy_control_is_reference_independent():
    muav_env_spec = importlib.util.spec_from_file_location(
        "muav_env_direct", _DIR / "muav_env.py"
    )
    assert muav_env_spec is not None and muav_env_spec.loader is not None
    muav_env = importlib.util.module_from_spec(muav_env_spec)
    sys.modules[muav_env_spec.name] = muav_env
    muav_env_spec.loader.exec_module(muav_env)

    muav_dyn_spec = importlib.util.spec_from_file_location(
        "muav_dynamics_direct", _DIR / "muav_dynamics.py"
    )
    assert muav_dyn_spec is not None and muav_dyn_spec.loader is not None
    muav_dyn = importlib.util.module_from_spec(muav_dyn_spec)
    sys.modules[muav_dyn_spec.name] = muav_dyn
    muav_dyn_spec.loader.exec_module(muav_dyn)

    env = muav_env.MuavSlungEnv(2, "cpu", muav_dyn.MuavModelCfg())
    action = torch.tensor(
        [
            [0.3, -0.2, 0.1, -0.4, 0.2, -0.1, -0.5, 0.0, 0.5],
            [0.3, -0.2, 0.1, -0.4, 0.2, -0.1, -0.5, 0.0, 0.5],
        ]
    )
    env.time[:] = torch.tensor([0.0, 7.0])
    control = env._policy_control(action)
    assert torch.allclose(control[0], control[1], atol=1e-6)


def test_muav_reset_curriculum_scale_ramps_up():
    muav_env_spec = importlib.util.spec_from_file_location(
        "muav_env_curriculum", _DIR / "muav_env.py"
    )
    assert muav_env_spec is not None and muav_env_spec.loader is not None
    muav_env = importlib.util.module_from_spec(muav_env_spec)
    sys.modules[muav_env_spec.name] = muav_env
    muav_env_spec.loader.exec_module(muav_env)

    muav_dyn_spec = importlib.util.spec_from_file_location(
        "muav_dynamics_curriculum", _DIR / "muav_dynamics.py"
    )
    assert muav_dyn_spec is not None and muav_dyn_spec.loader is not None
    muav_dyn = importlib.util.module_from_spec(muav_dyn_spec)
    sys.modules[muav_dyn_spec.name] = muav_dyn
    muav_dyn_spec.loader.exec_module(muav_dyn)

    cfg = muav_dyn.MuavModelCfg(
        reset_curriculum_initial_scale=0.1,
        reset_curriculum_env_steps=100,
    )
    env = muav_env.MuavSlungEnv(4, "cpu", cfg)
    assert abs(env._reset_noise_scale() - 0.1) < 1e-6
    env.total_env_steps = 50
    assert abs(env._reset_noise_scale() - 0.55) < 1e-6
    env.total_env_steps = 200
    assert abs(env._reset_noise_scale() - 1.0) < 1e-6
