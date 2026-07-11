"""Slung-payload physics + tracking regressions -- @integration (boots Isaac Sim).

The composed rig must behave like the mechanics it models: pendulum period, hover
tension, end-to-end mass split, and a wind path that injects nothing when disabled
(`scripts/validate_slung.py`); the classical circle-tracking report must keep its
no-wind payload RMS under the gate (`examples.slung_track`). Deselected by default;
run with `pytest -m integration` after `uv sync --group isaaclab`, on a GPU host.
"""

import os
from pathlib import Path
import re
import subprocess  # noqa: S404
import sys

import pytest

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[2]
_TIMEOUT_S = 900


def _run(*cmd: str) -> int:
    """Spawn an exit-code-honest Isaac subprocess (one boot per test)."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    proc = subprocess.run(  # noqa: S603
        [sys.executable, *cmd, "--headless"],
        cwd=_REPO,
        env=env,
        timeout=_TIMEOUT_S,
        check=False,
    )
    return proc.returncode


def test_slung_physics_validation():
    """Pendulum period, hover tension, PD hover thrust, wind-off parity."""
    assert _run("scripts/validate_slung.py") == 0


def test_slung_track_no_wind_gate(tmp_path):
    """The classical circle-tracking baseline holds its no-wind payload RMS gate."""
    out = tmp_path / "track.txt"
    code = _run(
        "-m",
        "isaacflight.examples.slung_track",
        "--seeds",
        "2",
        "--laps",
        "1",
        f"--out={out}",
    )
    verdict = out.read_text() if out.exists() else "(no verdict written)"
    assert code == 0, verdict
    m = re.search(r"no-wind rms=([\d.]+)", verdict)
    assert m is not None and float(m[1]) < 0.2, verdict
