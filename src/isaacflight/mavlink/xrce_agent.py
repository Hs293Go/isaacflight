"""Launch / kill the Micro XRCE-DDS Agent -- the PX4 <-> ROS2/DDS bridge (stdlib only).

PX4's `uxrce_dds_client` (autostarted in SITL) speaks the XRCE-DDS wire protocol to this
Agent, which bridges it onto a DDS network the ROS2 side subscribes to. isaacflight
never touches DDS -- this is only a convenience launcher (like `Px4Process` for PX4),
so the passive `sitl_launch` can bring up the whole PX4/Isaac/ROS stack with one
command. The controller stays an EXTERNAL ROS2 node.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import shutil
import subprocess  # noqa: S404

DEFAULT_AGENT = "MicroXRCEAgent"


class XrceAgent:
    """Manage one Micro XRCE-DDS Agent subprocess (UDP transport for PX4 SITL)."""

    def __init__(self, *, port: int = 8888, binary: str = DEFAULT_AGENT):
        """Configure the Agent.

        Args:
            port: UDP port the Agent listens on (PX4's `UXRCE_DDS_PRT`, default 8888).
            binary: the Agent executable (`MicroXRCEAgent` on PATH by default).
        """
        self._port = port
        self._binary = binary
        self._proc: subprocess.Popen | None = None
        self._log = None

    def command(self) -> list[str]:
        """The argv to launch the Agent on UDP (`MicroXRCEAgent udp4 -p <port>`)."""
        return [self._binary, "udp4", "-p", str(self._port)]

    @property
    def running(self) -> bool:
        """Whether the Agent subprocess is alive."""
        return self._proc is not None and self._proc.poll() is None

    def launch(self, log_path: str | os.PathLike | None = None) -> None:
        """Start the Agent in the background (idempotent); raise if binary absent.

        Output goes to `log_path` (or is discarded) -- never inherited, so an orphaned
        Agent can't stall the caller's stdout capture.
        """
        if self.running:
            return
        if shutil.which(self._binary) is None and not Path(self._binary).exists():
            raise FileNotFoundError(
                f"Micro XRCE-DDS Agent not found: {self._binary!r} "
                "(install eProsima Micro-XRCE-DDS-Agent or pass its path)"
            )
        self._log = (
            Path(log_path).open("w", encoding="utf-8")  # noqa: SIM115
            if log_path
            else None
        )
        out = self._log if self._log is not None else subprocess.DEVNULL
        self._proc = subprocess.Popen(  # noqa: S603 (fixed argv, no shell)
            self.command(), stdout=out, stderr=subprocess.STDOUT, shell=False
        )

    def kill(self) -> None:
        """Kill the Agent + close its log (idempotent)."""
        if self._proc is not None:
            self._proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._proc.wait(timeout=5.0)
            self._proc = None
        if self._log is not None:
            self._log.close()
            self._log = None

    def __enter__(self) -> XrceAgent:
        """Launch on context entry."""
        self.launch()
        return self

    def __exit__(self, *exc: object) -> None:
        """Kill on context exit."""
        self.kill()

    def __del__(self) -> None:
        """Best-effort cleanup if a leaked Agent is garbage-collected."""
        with contextlib.suppress(Exception):
            self.kill()
