"""Task-resolution unit tests -- torch-only, no sim boot, no global registry.

The three resolution paths of `examples._tasks.resolve_task_factory`: builtin names
(parameterized from the run cfg), explicit `module:attr` import paths, and the
task-dir scan (`<task_dir>/<name>.py` exposing `make`). Failures must be loud and
name the alternatives.
"""

import sys

import pytest

from isaacflight.examples._config import load_run_cfg
from isaacflight.examples._tasks import resolve_task_factory
from isaacflight.task import Task

_STUB = '''
import torch

from isaacflight import Task


class StubTask(Task):
    """A minimal contract-complete task for resolver tests."""

    OBS_DIM = 1

    def __init__(self, num_envs, device):
        self._n = num_envs
        _ = device

    def observation(self, state):
        return torch.zeros(self._n, 1)

    def reward(self, state):
        return torch.zeros(self._n)

    def done(self, state):
        return torch.zeros(self._n, dtype=torch.bool)

    def reset(self, env_ids=None):
        pass


def make(num_envs, device):
    return StubTask(num_envs, device)
'''


def test_builtin_names_resolve_and_take_cfg_params():
    """race/payload_track resolve from the builtin map, parameterized by the cfg."""
    cfg = load_run_cfg(["task=race", "env.track=figure8"])
    race = resolve_task_factory(cfg)(2, "cpu")
    assert isinstance(race, Task)
    assert race.gate_positions.shape == (8, 3)  # figure8 flowed through env.track
    cfg = load_run_cfg(["task=payload_track"])
    payload = resolve_task_factory(cfg)(2, "cpu")
    assert isinstance(payload, Task) and payload.OBS_DIM == 25


def test_module_attr_path_resolves_from_the_cwd(tmp_path, monkeypatch):
    """`module:attr` resolves a project-local module by CWD -- console scripts don't
    put the CWD on sys.path (python -m does), so the RESOLVER must."""
    (tmp_path / "stubmod_resolver.py").write_text(_STUB)
    monkeypatch.chdir(tmp_path)  # NOT on sys.path: the resolver has to add it
    try:
        cfg = load_run_cfg(["task=stubmod_resolver:make"])
        task = resolve_task_factory(cfg)(3, "cpu")
        assert isinstance(task, Task) and task.OBS_DIM == 1
        with pytest.raises(ValueError, match="no attribute"):
            resolve_task_factory(load_run_cfg(["task=stubmod_resolver:nope"]))
    finally:
        if str(tmp_path) in sys.path:
            sys.path.remove(str(tmp_path))
        sys.modules.pop("stubmod_resolver", None)


def test_task_dir_scan_resolves_bare_names(tmp_path):
    """A bare name loads <task_dir>/<name>.py and uses its `make`."""
    task_dir = tmp_path / "tasks"
    task_dir.mkdir()
    (task_dir / "stub.py").write_text(_STUB)
    cfg = load_run_cfg(["task=stub", f"task_dir={task_dir}"])
    task = resolve_task_factory(cfg)(4, "cpu")
    assert isinstance(task, Task)
    # a task module without `make` fails loudly, naming the convention
    (task_dir / "broken.py").write_text("x = 1\n")
    with pytest.raises(ValueError, match="make"):
        resolve_task_factory(load_run_cfg(["task=broken", f"task_dir={task_dir}"]))


def test_unknown_task_error_names_the_alternatives(tmp_path):
    """The failure lists builtins, the scanned dir's offerings, and module:attr."""
    task_dir = tmp_path / "tasks"
    task_dir.mkdir()
    (task_dir / "stub.py").write_text(_STUB)
    with pytest.raises(ValueError, match="race") as err:
        resolve_task_factory(load_run_cfg(["task=nope", f"task_dir={task_dir}"]))
    msg = str(err.value)
    assert "payload_track" in msg and "stub" in msg and "module:attr" in msg
