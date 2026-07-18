"""Structured run config for the packaged trainer + the eval examples (OmegaConf).

ONE place for the run defaults, overridable on the CLI with dotted `key=value` pairs
(OmegaConf style) instead of a per-script argparse pile. Launcher flags (`--headless`,
`--device`, ...) stay as argparse for AppLauncher; everything else is a dotted override
merged over these defaults:

    isaacflight-train env.num_envs=8192 agent.max_iterations=400
    python -m isaacflight.examples.race_eval  run_name=hover_shaped play.steps=600

The schema is in struct mode, so a typo'd key (`agent.max_iters=...`) RAISES rather than
silently doing nothing. torch-free and isaaclab-free: safe to import any time (and to
unit-test without a sim boot).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, cast

from omegaconf import OmegaConf

if TYPE_CHECKING:
    from omegaconf import DictConfig


@dataclass
class EnvCfg:
    """Env knobs (the rest stay at `LabVectorizedEnvCfg` defaults)."""

    num_envs: int = 4096
    episode_length_s: float = 8.0
    collide_crash: bool = False  # race: gates are kill-planes (IDR parity)
    track: str = "diamond"  # race course: "diamond" (4-gate) | "figure8" (IDR, 8)
    airframe: str = "sourceone_racer"  # conf/airframe/<name>.yaml (USD + geometry)
    # The overrides use the SAME sentinels as LabVectorizedEnvCfg ("" / 0.0 = keep the
    # airframe spec) so the value passes through _builders unchanged.
    plant: str = ""  # override motor: "" (spec) | "linear" | "classical"
    max_thrust: float = 0.0  # override the airframe's per-rotor max thrust [N] (0=spec)
    dr_max_thrust: float = 0.0  # per-env motor-DR band (0 = off), e.g. 0.1 = +/-10%
    dr_tau: float = 0.0  # per-env motor time-constant band (classical plant only)
    action_mode: str = "rotor"  # "rotor" (per-rotor) | "ctbr" (thrust + body rates)
    ctbr_rate_max: float = 3.0  # |body-rate setpoint| ceiling [rad/s] (ctbr only)
    obs_source: str = "truth"  # "truth" (oracle) | "eskf" (sensors -> batched filter)
    latency_lo: int = 0  # per-env action delay band [physics steps], resampled per
    latency_hi: int = 0  # episode; hi=0 = off (a real offboard loop is 5-20 ms)
    # Slung rig + wind (isaacflight.payload / .wind). task=payload_track force-enables
    # the rig; `payload=true` composes it under any other task (hover-with-payload).
    payload: bool = False  # compose the PayloadCfg-default rig onto the craft
    wind_speed_lo: float = 0.0  # steady-wind DR band [m/s]: per-episode speed in
    wind_speed_hi: float = 0.0  # [lo, hi] at a random heading; hi=0 -> no steady wind
    wind_gust_std: float = 0.0  # FIXED OU gust std [m/s] (tau 1 s); 0 = no gusts
    wind_gust_hi: float = 0.0  # per-episode gust-std DR in [0, hi] m/s (policies also
    #   fly calm air); overrides wind_gust_std when > 0


@dataclass
class AgentCfg:
    """PPO knobs commonly swept; deep architecture stays in `make_agent_cfg`."""

    seed: int = 42
    num_steps_per_env: int = 24
    max_iterations: int = 200
    save_interval: int = 50
    learning_rate: float = 3.0e-4
    gamma: float = 0.999
    entropy_coef: float = 0.0  # exploration floor (the hover recipe uses 0.005)
    obs_normalization: bool = False  # rsl_rl running-mean obs norm (actor+critic)
    resume: str | None = None  # checkpoint .pt to resume from (model + optimizer +
    #   obs-norm state all restore; iteration numbering continues); None = fresh


@dataclass
class PlayCfg:
    """Rollout/eval knobs for `race_eval.py`."""

    num_envs: int = 64
    steps: int = 400
    seed: int = 7
    checkpoint: str | None = None  # explicit .pt; None -> latest in the run's log dir


@dataclass
class RunCfg:
    """Top-level run config: shared identity + the env/agent/play groups."""

    task: str = "race"  # builtin name ("race" | "payload_track"), an explicit
    #   "module:attr" import path, or a bare name found as <task_dir>/<name>.py
    task_dir: str = "tasks"  # scanned for bare task names (module exposes `make`)
    run_name: str = "race"
    log_root: str | None = None  # None -> <repo>/train_out
    env: EnvCfg = field(default_factory=EnvCfg)
    agent: AgentCfg = field(default_factory=AgentCfg)
    play: PlayCfg = field(default_factory=PlayCfg)


def load_run_cfg(overrides: list[str]) -> DictConfig:
    """Merge dotted `key=value` CLI overrides over the structured `RunCfg` defaults.

    Args:
        overrides: leftover CLI tokens after argparse (e.g. ``["env.num_envs=8192"]``).

    Returns:
        A struct-mode `DictConfig` with the `RunCfg` schema (unknown keys raise).
    """
    base = OmegaConf.structured(RunCfg)
    merged = OmegaConf.merge(base, OmegaConf.from_dotlist(list(overrides)))
    return cast("DictConfig", merged)


def recall_run_cfg(overrides: list[str]) -> DictConfig:
    """Run-dir recall for evals: defaults <- the run's saved train cfg <- CLI.

    The trainer writes ``run_cfg.yaml`` beside the checkpoints, so pointing an eval
    at a ``run_name`` recalls the task, obs-normalization, and env knobs the
    checkpoint was trained with -- no hand-matched flags. Explicit CLI overrides
    still win, and an explicit ``play.checkpoint=`` skips recall entirely (the run
    dir is not that checkpoint's provenance). Runs predating the sidecar fall back
    to plain `load_run_cfg` semantics.
    """
    base = OmegaConf.structured(RunCfg)
    cli = OmegaConf.from_dotlist(list(overrides))
    probe = cast("DictConfig", OmegaConf.merge(base, cli))
    if probe.play.checkpoint:
        return probe
    sidecar = log_dir_for(probe) / "run_cfg.yaml"
    if not sidecar.exists():
        return probe
    merged = OmegaConf.merge(base, OmegaConf.load(sidecar), cli)
    return cast("DictConfig", merged)


def log_dir_for(cfg: DictConfig) -> Path:
    """Run log/checkpoint dir: cfg.log_root (or ./train_out) / run_name.

    The default is cwd-relative (not package-relative) so an installed wheel does not
    try to write into site-packages; running from the repo root lands in the usual
    <repo>/train_out.
    """
    root = Path(cfg.log_root) if cfg.log_root else Path.cwd() / "train_out"
    return root / cfg.run_name


def resolve_checkpoint(cfg: DictConfig) -> Path:
    """The rollout checkpoint: `play.checkpoint` if set, else the newest model_*.pt.

    "Newest" is by training-iteration index in the run's log dir (model_150.pt beats
    model_99.pt), shared by every eval/demo script.
    """
    if cfg.play.checkpoint:
        return Path(cfg.play.checkpoint)
    log_dir = log_dir_for(cfg)
    cks = sorted(log_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1]))
    if not cks:
        raise FileNotFoundError(f"no model_*.pt under {log_dir} (train this run first)")
    return cks[-1]
