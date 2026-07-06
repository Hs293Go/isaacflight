"""Classical gain sweep on the Isaac plant -- @integration (boots Isaac Sim).

A small sweep must fly N drones on the articulation plant, discriminate good gains from
bad, and report a sane best. Deselected by default; run with `pytest -m integration`
after `uv sync --group isaaclab`, on a GPU host.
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


def test_sweep_finds_a_tight_tracking_tuning(tmp_path):
    """A small sweep exits 0: its best tuning HUGS the Split-S within 50 cm."""
    out = tmp_path / "sweep.txt"
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "isaacflight.examples.classical_sweep",
            "--n_envs",
            "128",
            f"--out={out}",
            "--headless",
        ],
        cwd=_REPO,
        env=env,
        timeout=_TIMEOUT_S,
        check=False,
    )
    verdict = out.read_text() if out.exists() else "(no verdict written)"
    assert proc.returncode == 0, verdict  # exit 0 iff the best tracking RMS < 50 cm
    m = re.search(r"best RMS ([\d.]+) cm \(median ([\d.]+) cm\)", verdict)
    assert m is not None, verdict
    best, median = float(m[1]), float(m[2])
    assert best < 50.0  # the best tuning hugs the Split-S tightly on the real plant
    assert best <= median  # the sweep discriminates: the argmin beats the median
