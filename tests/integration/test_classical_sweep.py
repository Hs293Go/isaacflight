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


def test_sweep_finds_a_mission_completing_tuning(tmp_path):
    """A small sweep exits 0: its best tuning flies classical_nav's whole mission."""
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
            "--total_steps",
            "3000",
            f"--out={out}",
            "--headless",
        ],
        cwd=_REPO,
        env=env,
        timeout=_TIMEOUT_S,
        check=False,
    )
    verdict = out.read_text() if out.exists() else "(no verdict written)"
    assert proc.returncode == 0, verdict  # exit 0 iff the best tuning reaches every wp
    best = re.search(r"best reaches (\d+)/(\d+), score=([\d.]+)", verdict)
    allwp = re.search(r": (\d+) reached all (\d+)", verdict)
    assert best is not None and allwp is not None, verdict
    reached, n_wp, score = int(best[1]), int(best[2]), float(best[3])
    assert reached == n_wp  # the best tuning completes classical_nav's mission
    assert score < 1.0  # a completer's score is just its tracking tiebreak (< 1)
    assert int(allwp[1]) >= 1  # the sweep discriminates: at least one tuning finishes
