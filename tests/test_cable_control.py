"""Torch-only tests for the active cable controller."""

import torch

from isaacflight.cable_control import CableControllerCfg, CablePdL1Controller


def test_cable_controller_hover_feedforward_and_force_sign():
    """A vertical static cable commands hanging weight; extension error retracts."""
    ctl = CablePdL1Controller(2, "cpu", 0.01, hanging_mass=0.565)
    ids = torch.arange(2)
    rate = torch.zeros(2)
    ctl.reset(ids, rate)
    length = torch.tensor([1.0, 1.1])
    ref = torch.ones(2)
    force, accel = ctl.command(
        length,
        rate,
        ref,
        torch.zeros(2),
        torch.zeros(2),
        torch.ones(2),
    )
    assert abs(float(force[0]) - 0.565 * 9.81) < 1e-5
    assert accel[1] < accel[0]
    assert force[1] > force[0]  # too long -> retract harder


def test_cable_controller_l1_rejects_matched_acceleration_bias():
    """The filtered estimate converges under a constant acceleration mismatch."""
    cfg = CableControllerCfg(force_limit=100.0)
    ctl = CablePdL1Controller(1, "cpu", 0.01, 0.565, cfg)
    length = torch.ones(1)
    rate = torch.zeros(1)
    ctl.reset(None, rate)
    bias = 0.4
    for _ in range(500):
        _force, command = ctl.command(
            length,
            rate,
            torch.ones(1),
            torch.zeros(1),
            torch.zeros(1),
            torch.ones(1),
        )
        rate += 0.01 * (command + bias)
        length += 0.01 * rate
    assert abs(float(length - 1.0)) < 0.03
    assert abs(float(ctl.d_filtered - bias)) < 0.08
