"""Launch / kill a PX4 SITL process for the HIL backend (pure stdlib -- no pymavlink).

Ports Pegasus's `PX4LaunchTool` but fixes its bug: Pegasus does `self.environment =
os.environ; self.environment["PX4_SIM_MODEL"] = model`, MUTATING the global env (a race
when several vehicles launch). Each launch here gets its OWN env copy. Runs the prebuilt
SITL binary (`make px4_sitl_default`); the MAVLink link is the transport's concern, not
this launcher's.
"""

from __future__ import annotations

import contextlib
import os
from pathlib import Path
import shutil
import subprocess  # noqa: S404
import tempfile

DEFAULT_PX4_DIR = (
    Path(os.getenv("PX4_DIR", "~/src/PX4-Autopilot")).expanduser().resolve()
)

# Opinionated terminal emulators (preference order) and the flag that runs a command.
# `x-terminal-emulator` is Debian's configurable default; most take `-e <cmd...>`,
# gnome-terminal takes `-- <cmd...>`, and kitty runs the command directly.
_TERMINALS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("x-terminal-emulator", ("-e",)),
    ("gnome-terminal", ("--",)),
    ("konsole", ("-e",)),
    ("xterm", ("-e",)),
    ("alacritty", ("-e",)),
    ("kitty", ()),
)


def _terminal_prefix() -> list[str] | None:
    """The argv prefix of the first terminal emulator on PATH, or None if none found."""
    for binary, flags in _TERMINALS:
        found = shutil.which(binary)
        if found is not None:
            return [found, *flags]
    return None


class Px4Process:
    """Manage one PX4 SITL subprocess: build command/env, launch, kill, context-manage.

    The command/env are pure functions (`command`, `environ`) so they unit-test without
    launching anything; `launch`/`kill` do the actual process I/O (exercised live).
    """

    def __init__(
        self,
        px4_dir: str | os.PathLike = DEFAULT_PX4_DIR,
        *,
        vehicle_id: int = 0,
        model: str = "iris",
    ):
        """Configure for a PX4 checkout.

        Args:
            px4_dir: path to the PX4-Autopilot checkout (built with px4_sitl_default).
            vehicle_id: instance id; offsets the MAVLink port PX4 opens.
            model: `PX4_SIM_MODEL` airframe (e.g. "iris" for a generic quad).
        """
        self._px4_dir = Path(px4_dir).expanduser()
        self._vehicle_id = vehicle_id
        self._model = model
        self._proc: subprocess.Popen | None = None
        self._root_fs: tempfile.TemporaryDirectory | None = None
        self._log = None

    @property
    def binary(self) -> Path:
        """The prebuilt SITL binary."""
        return self._px4_dir / "build/px4_sitl_default/bin/px4"

    def command(self) -> list[str]:
        """The argv to launch PX4 SITL (HIL: the px4 binary, fed over MAVLink)."""
        rom = self._px4_dir / "ROMFS/px4fmu_common"
        rc_script = rom / "init.d-posix/rcS"
        return [
            str(self.binary),
            str(rom) + "/",
            "-s",
            str(rc_script),
            "-i",
            str(self._vehicle_id),
            "-d",
        ]

    def environ(self) -> dict[str, str]:
        """A COPY of the env with `PX4_SIM_MODEL` set (never mutates os.environ)."""
        env = dict(os.environ)
        env["PX4_SIM_MODEL"] = self._model
        return env

    @property
    def running(self) -> bool:
        """Whether the subprocess is alive."""
        return self._proc is not None and self._proc.poll() is None

    def launch(
        self, log_path: str | os.PathLike | None = None, *, terminal: bool = False
    ) -> None:
        """Start PX4 in the background (idempotent); raises if the binary is missing.

        PX4's stdout/stderr go to `log_path` (or are discarded) -- NEVER inherited: an
        orphaned PX4 holding the parent's stdout pipe stalls the caller's capture.

        With `terminal=True`, PX4 runs in a new terminal window (so its console + `pxh>`
        shell are visible) via the first emulator on PATH (see `_TERMINALS`); if none is
        found it warns and falls back to the windowless launch above.
        """
        if self.running:
            return
        if not self.binary.exists():
            raise FileNotFoundError(f"PX4 SITL binary not built: {self.binary}")
        self._root_fs = tempfile.TemporaryDirectory()
        if terminal:
            prefix = _terminal_prefix()
            if prefix is not None:
                # PX4's output shows in the terminal window; the launcher's own stdio is
                # discarded (never inherited -> no orphaned-pipe stall).
                self._proc = subprocess.Popen(  # noqa: S603 (fixed argv, no shell)
                    [*prefix, *self.command()],
                    cwd=self._root_fs.name,
                    env=self.environ(),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    shell=False,
                )
                return
            names = ", ".join(binary for binary, _ in _TERMINALS)
            print(
                f"[px4] no terminal emulator found (tried {names}) -- "
                "running PX4 without a window",
                flush=True,
            )
        # the handle must outlive this call (it is the subprocess stdout) -> on self
        self._log = (
            Path(log_path).open("w", encoding="utf-8")  # noqa: SIM115
            if log_path
            else None
        )
        out = self._log if self._log is not None else subprocess.DEVNULL
        self._proc = subprocess.Popen(  # noqa: S603 (fixed argv, no shell)
            self.command(),
            cwd=self._root_fs.name,
            env=self.environ(),
            stdout=out,
            stderr=subprocess.STDOUT,
            shell=False,
        )

    def kill(self) -> None:
        """Kill PX4, close its log, and clean its scratch filesystem (idempotent)."""
        if self._proc is not None:
            self._proc.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                self._proc.wait(timeout=5.0)
            self._proc = None
        if self._log is not None:
            self._log.close()
            self._log = None
        if self._root_fs is not None:
            self._root_fs.cleanup()
            self._root_fs = None

    def __enter__(self) -> Px4Process:
        """Launch on context entry."""
        self.launch()
        return self

    def __exit__(self, *exc: object) -> None:
        """Kill on context exit."""
        self.kill()

    def __del__(self) -> None:
        """Best-effort cleanup if a leaked process is garbage-collected."""
        with contextlib.suppress(Exception):  # GC-time best effort
            self.kill()
