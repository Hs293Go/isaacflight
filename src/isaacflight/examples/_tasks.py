"""Task resolution for the unified trainer: builtin names, module paths, a task dir.

ONE resolution order and NO global registry -- no import-side-effect `register()`
magic, no stringly-typed lookups that depend on what happened to get imported first:

1. **`module:attr`** -- an explicit import path to any `(num_envs, device) -> Task`
   callable (a `Task` subclass qualifies when its `__init__` takes that signature).
   The resolver puts the CWD on `sys.path` first, so a project-local module resolves
   from your project root under BOTH entry styles -- `python -m` does that natively,
   but an installed console script (`isaacflight-train`) does not.
2. **A builtin name** -- the in-tree reference tasks (`race`, `payload_track`),
   parameterized from the run config.
3. **A task-dir scan** -- `<task_dir>/<name>.py` (``RunCfg.task_dir``, default
   ``tasks``), loaded by file path; the module must expose
   ``make(num_envs, device) -> Task`` (the scan convention).

Torch-only import surface (the builtins pull their task modules; no isaaclab), so
resolution unit-tests without a sim boot.
"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys
from typing import TYPE_CHECKING

from isaacflight.examples.hover_task import HoverTask
from isaacflight.examples.race_task import (
    DEFAULT_GATE_POS,
    DEFAULT_GATE_YAW,
    FIGURE8_GATE_POS,
    FIGURE8_GATE_YAW,
    RaceTask,
)
from isaacflight.examples.slung_task import PayloadTrackTask
from isaacflight.payload import PayloadCfg

if TYPE_CHECKING:
    from omegaconf import DictConfig

    from isaacflight.task import TaskFactory


def _race_factory(cfg: DictConfig) -> TaskFactory:
    """RaceTask on the configured course (env.track, env.collide_crash)."""
    tracks = {
        "diamond": (DEFAULT_GATE_POS, DEFAULT_GATE_YAW),
        "figure8": (FIGURE8_GATE_POS, FIGURE8_GATE_YAW),
    }
    if cfg.env.track not in tracks:
        raise ValueError(f"unknown track '{cfg.env.track}' (use {' | '.join(tracks)})")
    gate_pos, gate_yaw = tracks[cfg.env.track]
    collide = cfg.env.collide_crash
    return lambda n, d: RaceTask(
        n, d, gate_pos=gate_pos, gate_yaw=gate_yaw, collide_crash=collide
    )


def _payload_factory(cfg: DictConfig) -> TaskFactory:
    """PayloadTrackTask over the rig make_env_cfg composes (one PayloadCfg source)."""
    _ = cfg
    length = PayloadCfg().cable_length
    return lambda n, d: PayloadTrackTask(n, d, cable_length=length)


def _hover_factory(cfg: DictConfig) -> TaskFactory:
    """HoverTask at its default target (the deploy lane's reference problem)."""
    _ = cfg
    return HoverTask


# The in-tree reference tasks. Downstream tasks do NOT go here -- they resolve by
# `module:attr` or the task dir; the kernel itself never names tasks.
BUILTIN_TASKS: dict[str, object] = {
    "race": _race_factory,
    "payload_track": _payload_factory,
    "hover": _hover_factory,
}


def resolve_task_factory(cfg: DictConfig) -> TaskFactory:
    """Resolve `cfg.task` to a `(num_envs, device) -> Task` factory (order above)."""
    spec = str(cfg.task)
    if ":" in spec:  # explicit module:attr path
        mod_name, attr = spec.split(":", 1)
        cwd = str(Path.cwd())
        if cwd not in sys.path:  # console scripts don't add the CWD; python -m does
            sys.path.insert(0, cwd)
        module = importlib.import_module(mod_name)
        factory = getattr(module, attr, None)
        if factory is None:
            raise ValueError(f"module '{mod_name}' has no attribute '{attr}'")
        return factory
    if spec in BUILTIN_TASKS:
        return BUILTIN_TASKS[spec](cfg)  # type: ignore[operator]
    candidate = Path(cfg.task_dir) / f"{spec}.py"
    if candidate.exists():  # task-dir scan: load by file path, use its `make`
        mod_spec = importlib.util.spec_from_file_location(
            f"isaacflight_taskdir_{spec}", candidate
        )
        if mod_spec is None or mod_spec.loader is None:  # a .py path always loads
            raise ValueError(f"could not import task module {candidate}")
        module = importlib.util.module_from_spec(mod_spec)
        mod_spec.loader.exec_module(module)
        make = getattr(module, "make", None)
        if make is None:
            raise ValueError(
                f"task module {candidate} must expose make(num_envs, device) -> Task"
            )
        return make
    task_dir = Path(cfg.task_dir)
    scanned = sorted(p.stem for p in task_dir.glob("*.py")) if task_dir.is_dir() else []
    raise ValueError(
        f"unknown task '{spec}': builtins are {sorted(BUILTIN_TASKS)}; task_dir "
        f"'{cfg.task_dir}' offers {scanned or 'no task modules'}; or pass an "
        "explicit module:attr path"
    )
