"""SITL integration smokes: the PX4 stack, end-to-end against a live PX4.

Deselected by default (bare `pytest` runs only fast isaac-free units). This tier needs a
built PX4-Autopilot + the `sitl` group; the flight test also needs a GPU + `isaaclab`.
Run it as:

    env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
        pytest -m sitl

Each is spawned as a SUBPROCESS (Isaac can't cleanly re-init in-process, and hangs on
shutdown). The `scripts/sitl_*.py` are exit-honest (0 = OK, 1 = FAIL), so a test is just
"did it exit 0 within the timeout".
"""

import os
from pathlib import Path
import subprocess  # noqa: S404
import sys

import pytest

pytestmark = pytest.mark.sitl

_REPO = Path(__file__).resolve().parents[2]


def _spawn(script: str, *args: str, timeout: float) -> None:
    """Spawn an exit-honest SITL script and require a 0 (OK) exit within the timeout."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    proc = subprocess.run(  # noqa: S603
        [sys.executable, script, *args],
        cwd=_REPO,
        env=env,
        timeout=timeout,
        check=False,
    )
    assert proc.returncode == 0, f"{script} failed (exit {proc.returncode})"


def test_wire_roundtrip():
    """PX4 SITL lockstep round-trip establishes (no Isaac): codec + transport + FSM."""
    _spawn("scripts/sitl_smoke.py", timeout=180)


def test_px4_auto_takeoff():
    """PX4 arms + AUTO.TAKEOFFs the Isaac drone; the true position climbs."""
    _spawn("scripts/sitl_hover.py", "--headless", timeout=900)
