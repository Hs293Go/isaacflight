"""MAVLink transports: the byte/message channel the lockstep state machine drives.

Pluggable so the lockstep FSM is unit-tested against `LoopbackTransport` (in-memory, no
socket, no PX4) and run for real against `MavutilTransport` (pymavlink UDP/TCP to PX4).
`send` takes packed bytes (from `HilCodec`); `recv` returns decoded MAVLink messages.
This is the seam Pegasus lacks -- it talks to pymavlink directly inside the backend, so
its lockstep loop can only be exercised against a live autopilot.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from pymavlink import mavutil


@runtime_checkable
class Transport(Protocol):
    """A bidirectional MAVLink channel: send packed bytes, receive decoded messages."""

    def send(self, data: bytes) -> None:
        """Transmit already-packed MAVLink bytes."""
        ...

    def recv(self, timeout: float | None = None) -> list:
        """Return decoded messages now (optionally blocking up to `timeout`)."""
        ...

    def close(self) -> None:
        """Release the channel."""
        ...


class LoopbackTransport:
    """In-memory transport: `send` appends to the peer's inbox, `recv` parses ours.

    Built in linked pairs by `loopback_pair`; the two share crossed byte buffers so a
    test can stand in for PX4 (inject `HIL_ACTUATOR_CONTROLS`, read the `HIL_SENSOR` the
    session sent) with no socket and no autopilot.
    """

    def __init__(self, *, rx: bytearray, tx: bytearray):
        """Bind our inbox `rx` and the peer's `tx`; own a parser for decoding."""
        self._rx = rx
        self._tx = tx
        self._parser = mavutil.mavlink.MAVLink(None)

    def send(self, data: bytes) -> None:
        """Append packed bytes to the peer's inbox."""
        self._tx.extend(data)

    def recv(self, timeout: float | None = None) -> list:
        """Decode and return whatever has arrived (non-blocking; `timeout` ignored)."""
        _ = timeout
        data = bytes(self._rx)
        self._rx.clear()
        return self._parser.parse_buffer(data) or []

    def close(self) -> None:
        """Drop any buffered bytes."""
        self._rx.clear()


def loopback_pair() -> tuple[LoopbackTransport, LoopbackTransport]:
    """Two linked `LoopbackTransport`s with crossed buffers (sim side, PX4 side)."""
    buf_a, buf_b = bytearray(), bytearray()
    a = LoopbackTransport(rx=buf_a, tx=buf_b)
    b = LoopbackTransport(rx=buf_b, tx=buf_a)
    return a, b


class MavutilTransport:
    """Real pymavlink channel to PX4 (e.g. `"udpin:localhost:14560"`)."""

    def __init__(self, connection_string: str):
        """Open the pymavlink connection (lazy until first I/O for some link types)."""
        self._conn = mavutil.mavlink_connection(connection_string)

    def send(self, data: bytes) -> None:
        """Write packed bytes to the link."""
        self._conn.write(data)

    def recv(self, timeout: float | None = None) -> list:
        """Drain available messages, blocking up to `timeout` for the first."""
        out: list = []
        msg = self._conn.recv_match(blocking=bool(timeout), timeout=timeout)
        while msg is not None:
            out.append(msg)
            msg = self._conn.recv_match(blocking=False)
        return out

    def close(self) -> None:
        """Close the underlying connection."""
        self._conn.close()
