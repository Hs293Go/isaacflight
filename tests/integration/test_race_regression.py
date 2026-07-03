"""Race regression: the blessed policy still clears the course on the current env.

A REGRESSION oracle, not a demo. Pins a known-good checkpoint (race_v2 — trained +
validated at mean_gates ~27 / 100% survival) and asserts a FLOOR well below that, so an
env / dynamics / obs / frame regression (a gate-normal flip, a plant-authority drift)
reds the suite while honest tuning does not. Deselected by default; run with
`pytest -m integration` after `uv sync --group isaaclab`.
"""

import os
from pathlib import Path
import re
import subprocess  # noqa: S404
import sys

import pytest

pytestmark = pytest.mark.integration

_REPO = Path(__file__).resolve().parents[2]
_BLESSED = _REPO / "tests" / "integration" / "race_blessed.pt"
_MIN_GATES = 10.0  # blessed ~27; a ~0.37x floor catches regressions, tolerates variance
_MIN_SURVIVAL = 0.5  # blessed 1.0
_TIMEOUT_S = 900


def test_blessed_policy_still_races():
    """The blessed policy clears the course floor on the current env."""
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env["OMNI_KIT_ACCEPT_EULA"] = "YES"
    proc = subprocess.run(  # noqa: S603
        [
            sys.executable,
            "-m",
            "isaacflight.examples.eval_survival",
            "task=race",
            "agent.obs_normalization=true",
            f"play.checkpoint={_BLESSED}",
            "play.num_envs=64",
            "env.episode_length_s=12",
            "--headless",
        ],
        cwd=_REPO,
        env=env,
        timeout=_TIMEOUT_S,
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    m = re.search(r"mean_gates=([\d.]+) survival=([\d.]+)%", proc.stdout)
    assert m is not None, f"no verdict line in output:\n{proc.stdout[-2000:]}"
    gates, survival = float(m.group(1)), float(m.group(2)) / 100.0
    assert gates >= _MIN_GATES, f"regressed: mean_gates {gates:.2f} < {_MIN_GATES}"
    assert survival >= _MIN_SURVIVAL, (
        f"regressed: survival {survival:.2f} < {_MIN_SURVIVAL}"
    )
