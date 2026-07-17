"""ActionDelay unit suite -- torch-only, no sim boot.

Pins the transport-latency semantics: pass-through at [0, 0], exact k-step delay,
zeroed history on reset (a benign hold, not a stale replay), per-env delays inside
the band, and row-scoped reset independence.
"""

import pytest
import torch

from isaacflight import ActionDelay


def test_zero_band_is_passthrough():
    d = ActionDelay(3, 2, 0, 0, "cpu")
    a = torch.randn(3, 2)
    assert torch.equal(d.step(a), a)


def test_fixed_delay_returns_k_old_actions():
    d = ActionDelay(2, 1, 2, 2, "cpu")
    outs = [d.step(torch.full((2, 1), float(k + 1))) for k in range(5)]
    # the first `delay` steps replay the zeroed history, then a_{k-2}
    assert [float(o[0, 0]) for o in outs] == [0.0, 0.0, 1.0, 2.0, 3.0]


def test_per_env_delays_sample_inside_the_band():
    torch.manual_seed(0)
    d = ActionDelay(256, 1, 1, 3, "cpu")
    assert int(d.delays.min()) >= 1 and int(d.delays.max()) <= 3
    assert len(set(d.delays.tolist())) > 1  # actually per-env, not one shared draw


def test_reset_is_row_scoped():
    d = ActionDelay(2, 1, 1, 1, "cpu")
    d.step(torch.tensor([[5.0], [7.0]]))
    d.reset(torch.tensor([0]))  # env 0 respawns; env 1 keeps its history
    out = d.step(torch.tensor([[9.0], [9.0]]))
    # the ring stores actions verbatim, so exact equality is the correct check
    assert torch.equal(out, torch.tensor([[0.0], [7.0]]))


def test_invalid_band_raises():
    with pytest.raises(ValueError, match="lo <= hi"):
        ActionDelay(1, 1, 3, 1, "cpu")
