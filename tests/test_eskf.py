"""Basic ESKF -- torch-only, no sim boot.

Validates that IMU prediction + position correction track a known truth: a static
hover stays put, and a constant-velocity truth has its (unobserved-at-init) velocity
recovered from the position fixes alone.
"""

from __future__ import annotations

import torch

from isaacflight.eskf import Eskf, EskfConfig

_G = 9.81
_IDENT = torch.tensor([0.0, 0.0, 0.0, 1.0])


def test_static_hover_estimate_stays_at_truth():
    """At rest and level (accel=(0,0,g), gyro=0), the estimate does not drift."""
    p0 = torch.tensor([0.0, 0.0, 1.5])
    eskf = Eskf(position=p0, attitude=_IDENT, device="cpu")
    accel = torch.tensor([0.0, 0.0, _G])
    gyro = torch.zeros(3)
    for _ in range(300):
        eskf.predict(accel, gyro, dt=0.01)
        eskf.update_position(p0)
    s = eskf.state()
    assert torch.allclose(s.position[0], p0, atol=1e-2)
    assert torch.allclose(s.linear_velocity[0], torch.zeros(3), atol=1e-2)
    assert torch.allclose(s.attitude[0], _IDENT, atol=1e-2)


def test_constant_velocity_is_recovered_from_position_fixes():
    """Init v=0; position fixes on moving truth recover the velocity estimate."""
    p0 = torch.tensor([0.0, 0.0, 1.5])
    v_true = torch.tensor([1.0, -0.5, 0.0])  # m/s
    eskf = Eskf(position=p0, attitude=_IDENT, device="cpu")
    accel = torch.tensor([0.0, 0.0, _G])  # level, zero kinematic accel
    gyro = torch.zeros(3)
    dt = 0.01
    for k in range(600):
        eskf.predict(accel, gyro, dt)
        eskf.update_position(p0 + v_true * ((k + 1) * dt))
    s = eskf.state()
    assert torch.allclose(s.position[0], p0 + v_true * (600 * dt), atol=0.05)
    assert torch.allclose(s.linear_velocity[0], v_true, atol=0.1)


def test_state_shapes_and_bias_corrected_rate():
    """state() returns a batched (n=1) State; rate = last gyro - estimated gyro bias."""
    eskf = Eskf(
        position=torch.zeros(3),
        attitude=_IDENT,
        device="cpu",
        config=EskfConfig(),
    )
    gyro = torch.tensor([0.05, -0.02, 0.10])
    eskf.predict(torch.tensor([0.0, 0.0, _G]), gyro, dt=0.01)
    s = eskf.state()
    assert s.position.shape == (1, 3)
    assert s.attitude.shape == (1, 4)
    assert s.angular_velocity.shape == (1, 3)
    # no correction yet -> gyro bias is ~0, so the reported rate is the raw gyro
    assert torch.allclose(s.angular_velocity[0], gyro - eskf.gyro_bias, atol=1e-6)
