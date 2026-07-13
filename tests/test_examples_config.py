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


def test_payload_track_fields_parse():
    """The slung/wind knobs land typed; task=payload_track is a known task name."""
    cfg = load_run_cfg([
        "task=payload_track",
        "env.payload=true",
        "env.wind_speed_hi=6.0",
        "env.wind_gust_std=1.0",
    ])
    assert cfg.task == "payload_track"
    assert cfg.env.payload is True
    assert cfg.env.wind_speed_lo == pytest.approx(0.0)
    assert cfg.env.wind_speed_hi == pytest.approx(6.0)
    assert cfg.env.wind_gust_std == pytest.approx(1.0)
    # fixed-level gusts unless the band is set
    assert cfg.env.wind_gust_hi == pytest.approx(0.0)


def test_recall_run_cfg_reads_the_sidecar_with_cli_priority(tmp_path):
    """Recall order: defaults <- run_cfg.yaml <- CLI; explicit checkpoint skips it."""
    from omegaconf import OmegaConf

    from isaacflight.examples._config import recall_run_cfg

    run = tmp_path / "p1"
    run.mkdir(parents=True)
    trained = load_run_cfg([
        "task=payload_track",
        "agent.obs_normalization=true",
        "run_name=p1",
        f"log_root={tmp_path}",
    ])
    OmegaConf.save(trained, run / "run_cfg.yaml")

    args = [f"log_root={tmp_path}", "run_name=p1"]
    cfg = recall_run_cfg(args)  # the sidecar supplies task + obs-norm
    assert cfg.task == "payload_track"
    assert cfg.agent.obs_normalization is True
    cfg = recall_run_cfg([*args, "task=race"])  # explicit CLI still wins
    assert cfg.task == "race"
    cfg = recall_run_cfg([*args, "play.checkpoint=x.pt"])  # explicit ckpt: no recall
    assert cfg.task == "race" and cfg.agent.obs_normalization is False
    cfg = recall_run_cfg([f"log_root={tmp_path}", "run_name=missing"])  # no sidecar
    assert cfg.task == "race"


def test_agent_resume_parses():
    """agent.resume is None by default and takes a checkpoint path override."""
    assert load_run_cfg([]).agent.resume is None
    cfg = load_run_cfg(["agent.resume=train_out/payload/model_499.pt"])
    assert cfg.agent.resume == "train_out/payload/model_499.pt"


def test_unknown_key_raises():
    """Struct mode: a typo'd key fails loudly rather than silently no-op'ing."""
    with pytest.raises(Exception, match="max_iters"):
        load_run_cfg(["agent.max_iters=400"])


def test_log_dir_for_uses_run_name(tmp_path):
    """log_dir_for honors an explicit log_root and appends run_name."""
    cfg = load_run_cfg([f"log_root={tmp_path}", "run_name=demo"])
    assert log_dir_for(cfg) == tmp_path / "demo"


def test_circle_trajectory_derivatives_are_consistent():
    """circle(): closed-form vel/acc match finite differences of pos; ring geometry."""
    import numpy as np

    from isaacflight.classical_gnc.trajectory import circle

    dt = 0.01
    refs = circle(dt, radius=1.5, lap_s=8.0, alt=1.0, laps=1)
    ts, pos, vel, acc = refs.ts, refs.pos, refs.vel, refs.acc
    assert ts.shape[0] == pos.shape[0] == vel.shape[0] == acc.shape[0]
    r = np.linalg.norm(pos[:, :2], axis=-1)
    assert np.allclose(r, 1.5, atol=1e-9) and np.allclose(pos[:, 2], 1.0)
    v_fd = np.gradient(pos, dt, axis=0)
    a_fd = np.gradient(vel, dt, axis=0)
    assert np.abs(v_fd[2:-2] - vel[2:-2]).max() < 1e-3
    assert np.abs(a_fd[2:-2] - acc[2:-2]).max() < 1e-3
    # closing a lap: the last sample returns to the start
    assert np.linalg.norm(pos[-1] - pos[0]) < 1e-6
