"""Integration smokes: boot Isaac Sim end-to-end and assert the whole stack runs.

Deselected by default -- bare `pytest` runs only the fast isaac-free units. Run this
tier explicitly, after `uv sync --group isaaclab`, on a GPU host:

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run pytest -m integration

Each smoke is spawned as a SUBPROCESS, not booted in-process: Isaac can't cleanly
re-init inside one interpreter and hangs on shutdown, so one boot per test with a hard
exit is the only robust shape. The `scripts/smoke_*.py` are exit-code-honest (0 = OK,
1 = FAIL), so a test is just "did it exit 0 within the timeout".
"""

import os
from pathlib import Path
import subprocess  # noqa: S404
import sys

import pytest

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[2]
_TIMEOUT_S = 900  # first boot compiles shaders; be generous


def _run_smoke(script: str, *extra: str) -> None:
    """Spawn a boot-smoke and require a 0 (OK) exit within the timeout."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    proc = subprocess.run(  # noqa: S603
        [sys.executable, script, "--headless", *extra],
        cwd=_REPO,
        env=env,
        timeout=_TIMEOUT_S,
        check=False,
    )
    assert proc.returncode == 0, f"{script} smoke failed (exit {proc.returncode})"


def test_vehicle_bridge_smoke():
    """ArticulationVehicle force-at-links holds hover and falls at zero thrust."""
    _run_smoke("scripts/smoke_vehicle.py")


def test_vectorized_runner_smoke():
    """LabVectorizedEnv constructs + steps; hover action out-holds random thrust."""
    _run_smoke("scripts/smoke_runner.py", "--num_envs", "16")


def test_slung_rig_smoke():
    """Composed slung rig: absorption, hang, tension, reset hygiene, wind response."""
    _run_smoke("scripts/smoke_slung.py", "--num_envs", "64")
