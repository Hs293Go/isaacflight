"""The OmegaConf run-config for the train/play examples (isaaclab-free, no sim boot)."""

from __future__ import annotations

import pytest

from isaacflight.examples._config import load_run_cfg, log_dir_for


def test_defaults():
    """No overrides -> the structured RunCfg defaults."""
    cfg = load_run_cfg([])
    assert cfg.run_name == "race"
    assert cfg.task == "race"
    assert cfg.env.num_envs == 4096
    assert cfg.agent.max_iterations == 200
    assert cfg.agent.gamma == pytest.approx(0.999)
    assert cfg.play.num_envs == 64
    assert cfg.play.checkpoint is None


def test_dotted_overrides():
    """Dotted key=value overrides land in the right group with the right types."""
    cfg = load_run_cfg([
        "run_name=hover_shaped",
        "env.num_envs=8192",
        "agent.max_iterations=400",
    ])
    assert cfg.run_name == "hover_shaped"
    assert cfg.env.num_envs == 8192 and isinstance(cfg.env.num_envs, int)
    assert cfg.agent.max_iterations == 400


def test_unknown_key_raises():
    """Struct mode: a typo'd key fails loudly rather than silently no-op'ing."""
    with pytest.raises(Exception, match="max_iters"):
        load_run_cfg(["agent.max_iters=400"])


def test_log_dir_for_uses_run_name(tmp_path):
    """log_dir_for honors an explicit log_root and appends run_name."""
    cfg = load_run_cfg([f"log_root={tmp_path}", "run_name=demo"])
    assert log_dir_for(cfg) == tmp_path / "demo"
