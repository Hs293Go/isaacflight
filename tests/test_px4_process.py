"""Px4Process launcher -- pure stdlib (no pymavlink, no PX4 launch).

Exercises command/env construction and the env-copy fix for Pegasus's global mutation,
without starting PX4.
"""

from __future__ import annotations

import os

import pytest

from isaacflight.mavlink import px4_process
from isaacflight.mavlink.px4_process import Px4Process


def test_command_includes_binary_instance_and_rc_script():
    """The argv points at the SITL binary and carries the instance id + rc script."""
    proc = Px4Process("/opt/PX4-Autopilot", vehicle_id=3, model="iris")
    cmd = proc.command()
    assert cmd[0].endswith("build/px4_sitl_default/bin/px4")
    assert "-i" in cmd and cmd[cmd.index("-i") + 1] == "3"
    assert cmd[cmd.index("-s") + 1].endswith("init.d-posix/rcS")


def test_environ_is_copied_not_mutated():
    """environ() sets PX4_SIM_MODEL on a COPY -- os.environ untouched (the bug fix)."""
    before = os.environ.get("PX4_SIM_MODEL")
    env = Px4Process("/opt/PX4-Autopilot", model="gz_x500").environ()
    assert env["PX4_SIM_MODEL"] == "gz_x500"
    assert os.environ.get("PX4_SIM_MODEL") == before  # global unchanged


def test_launch_raises_if_binary_missing():
    """A missing SITL build fails loudly at launch rather than silently."""
    proc = Px4Process("/nonexistent/PX4-Autopilot")
    with pytest.raises(FileNotFoundError):
        proc.launch()
    assert not proc.running


def test_terminal_prefix_picks_first_available(monkeypatch):
    """_terminal_prefix returns the first terminal on PATH with its run-command flag."""
    monkeypatch.setattr(
        "shutil.which", lambda b: "/usr/bin/xterm" if b == "xterm" else None
    )
    assert px4_process._terminal_prefix() == ["/usr/bin/xterm", "-e"]


def test_terminal_prefix_none_when_no_terminal(monkeypatch):
    """No terminal emulator on PATH -> None (caller warns, runs PX4 windowless)."""
    monkeypatch.setattr("shutil.which", lambda _b: None)
    assert px4_process._terminal_prefix() is None
