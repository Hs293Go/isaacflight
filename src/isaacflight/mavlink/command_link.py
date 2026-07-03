"""Px4CommandLink: GCS-side MAVLink link to PX4 (arm/mode/telemetry), over Transport.

The HIL link (`LockstepSession`/`HilCodec` on `tcpin:4560`) has PX4 fly the plant; this
is the SECOND link (`udpin:14540`) on which a ground station commands it -- present as a
GCS, send `COMMAND_LONG` (arm, set-mode, takeoff), and parse the telemetry PX4 streams
back (HEARTBEAT arm/mode, COMMAND_ACK, LOCAL_POSITION_NED, STATUSTEXT). Extracted from
the `sitl_hover` example so it is a tested module component, not inline loop code -- and
so the offboard setpoint stream (a later phase) has a link object to ride.

Like the lockstep path it drives a pluggable `Transport`, so the whole arm/mode/ack
dance unit-tests against a loopback with no socket and no PX4. We are the GCS (system
255); PX4 is the autopilot (system 1, component 1). Frames: commands are geodetic/NED at
the wire (the `px4_commands` builders own that); this layer is transport + parse only.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import TYPE_CHECKING

from pymavlink import mavutil

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from isaacflight.mavlink.transport import Transport

_M = mavutil.mavlink
_ARMED = _M.MAV_MODE_FLAG_SAFETY_ARMED
_INVALID = _M.MAV_AUTOPILOT_INVALID  # our GCS heartbeat uses this; PX4's does not

# PARAM_SET types -- the announced type MUST match PX4's stored type (else rejected).
# (COM_DISARM_* are FLOAT; UXRCE_DDS_SYNCT is INT32.)
PARAM_INT32 = _M.MAV_PARAM_TYPE_INT32
PARAM_REAL32 = _M.MAV_PARAM_TYPE_REAL32


@dataclass
class LinkStatus:
    """A snapshot of PX4's reported state from one `pump`, plus this pump's new events.

    `armed`/`custom_mode`/`base_mode` and `local_ned` are latched (carry across pumps);
    `new_acks`/`new_statustexts` are only what arrived in THIS pump (so a caller reacts
    once). `local_ned` is PX4's EKF estimate as sent -- NED, so z/vz are down-positive.
    """

    armed: bool = False
    base_mode: int = 0
    custom_mode: int = 0
    local_ned: tuple[float, float, float, float, float, float] | None = None
    new_acks: list[tuple[int, int]] = field(default_factory=list)
    new_statustexts: list[str] = field(default_factory=list)


class Px4CommandLink:
    """GCS-side command/telemetry link to PX4 over a `Transport` (arm/mode/acks)."""

    def __init__(
        self,
        transport: Transport,
        *,
        system_id: int = 255,
        component_id: int = 0,
        target_system: int = 1,
        target_component: int = 1,
        heartbeat_period: float = 1.0,
        poll: float = 0.002,
        clock: Callable[[], float] = time.monotonic,
    ):
        """Wire the link.

        Args:
            transport: the channel to PX4's onboard/GCS port (real or loopback).
            system_id: our MAVLink system id -- 255 is the ground-station convention.
            component_id: our component id (0 = ALL, mirroring pymavlink's GCS default).
            target_system: PX4's system id (learned from its heartbeat; default 1).
            target_component: PX4's autopilot component (1 = AUTOPILOT1).
            heartbeat_period: min seconds between our GCS heartbeats (PX4 gates arming
                on a live control source; ~1 Hz keeps it happy).
            poll: sleep between empty recv polls while waiting for a heartbeat [s].
            clock: monotonic time source (injectable for tests).
        """
        self._transport = transport
        self._mav = _M.MAVLink(None, srcSystem=system_id, srcComponent=component_id)
        self._target_system = target_system
        self._target_component = target_component
        self._heartbeat_period = heartbeat_period
        self._poll = poll
        self._clock = clock
        self._last_heartbeat = float("-inf")
        self._armed = False
        self._base_mode = 0
        self._custom_mode = 0
        self._local_ned: tuple[float, float, float, float, float, float] | None = None
        self._acks: list[tuple[int, int]] = []
        self._seen_status: set[str] = set()

    @property
    def target_system(self) -> int:
        """PX4's system id (learned from its heartbeat, else the default)."""
        return self._target_system

    @property
    def target_component(self) -> int:
        """PX4's autopilot component id."""
        return self._target_component

    @property
    def armed(self) -> bool:
        """Whether PX4's last heartbeat reported the vehicle armed."""
        return self._armed

    @property
    def local_ned(self) -> tuple[float, float, float, float, float, float] | None:
        """PX4's latest LOCAL_POSITION_NED estimate (x,y,z,vx,vy,vz), NED; None if none.

        Latched by `pump` -- lets a caller read PX4's EKF estimate when the commander
        (not the caller) owns the pump loop, without a second drain.
        """
        return self._local_ned

    @property
    def acks(self) -> list[tuple[int, int]]:
        """All (command, result) acks seen so far (accumulated across pumps)."""
        return self._acks

    def wait_heartbeat(self, timeout: float = 10.0) -> bool:
        """Block (up to `timeout`) for PX4's first HEARTBEAT; learn its sys/comp.

        Returns True once an autopilot heartbeat (autopilot != INVALID, i.e. not another
        GCS) arrives; False on timeout.
        """
        deadline = self._clock() + timeout
        while self._clock() < deadline:
            for msg in self._transport.recv(timeout=self._poll):
                if msg.get_type() == "HEARTBEAT" and msg.autopilot != _INVALID:
                    self._target_system = msg.get_srcSystem()
                    self._target_component = msg.get_srcComponent()
                    self._absorb_heartbeat(msg)
                    return True
            time.sleep(self._poll)
        return False

    def send_command(
        self, command: int, params: Sequence[float], *, confirmation: int = 0
    ) -> None:
        """Send a `COMMAND_LONG` to PX4 (`command`, `params` from `px4_commands`)."""
        p = list(params)
        msg = self._mav.command_long_encode(
            self._target_system, self._target_component, command, confirmation, *p
        )
        self._transport.send(msg.pack(self._mav))

    def set_param(
        self, name: str, value: float, *, param_type: int = PARAM_INT32
    ) -> None:
        """Send a `PARAM_SET` to PX4. `param_type` MUST match the param's stored type.

        PX4 rejects a type-mismatched set, so pass `PARAM_REAL32` for FLOAT params
        (e.g. `COM_DISARM_LAND` / `COM_DISARM_PRFLT`); the `PARAM_INT32` default suits
        int params (e.g. `UXRCE_DDS_SYNCT`). Fire-and-forget over the GCS link; PX4
        persists it on `param save`.
        """
        pid = name.encode("ascii")[:16]  # PARAM_SET.param_id is char[16]
        msg = self._mav.param_set_encode(
            self._target_system, self._target_component, pid, float(value), param_type
        )
        self._transport.send(msg.pack(self._mav))

    def send_setpoint(self, target, *, time_boot_ms: int = 0) -> None:
        """Stream one offboard setpoint (a `PositionTarget`/`AttitudeTarget`) to PX4.

        Duck-typed on `target.encode(mav, ...)` so the link stays decoupled from the
        setpoint types; the target owns the type_mask + ENU->NED conversion.
        """
        self._transport.send(
            target.encode(
                self._mav,
                time_boot_ms=time_boot_ms,
                target_system=self._target_system,
                target_component=self._target_component,
            )
        )

    def pump(self) -> LinkStatus:
        """Emit a keep-alive GCS heartbeat (rate-limited) and drain PX4's telemetry.

        Returns a `LinkStatus`: latched arm/mode/local-position plus the acks and
        (deduped) statustexts that arrived in THIS pump.
        """
        self._maybe_heartbeat()
        new_acks: list[tuple[int, int]] = []
        new_status: list[str] = []
        for msg in self._transport.recv():
            mtype = msg.get_type()
            if mtype == "HEARTBEAT" and msg.autopilot != _INVALID:
                self._absorb_heartbeat(msg)
            elif mtype == "COMMAND_ACK":
                new_acks.append((int(msg.command), int(msg.result)))
            elif mtype == "LOCAL_POSITION_NED":
                self._local_ned = (
                    float(msg.x),
                    float(msg.y),
                    float(msg.z),
                    float(msg.vx),
                    float(msg.vy),
                    float(msg.vz),
                )
            elif mtype == "STATUSTEXT":
                txt = msg.text.strip() if isinstance(msg.text, str) else str(msg.text)
                if txt and txt not in self._seen_status:
                    self._seen_status.add(txt)
                    new_status.append(txt)
        self._acks.extend(new_acks)
        return LinkStatus(
            armed=self._armed,
            base_mode=self._base_mode,
            custom_mode=self._custom_mode,
            local_ned=self._local_ned,
            new_acks=new_acks,
            new_statustexts=new_status,
        )

    def _absorb_heartbeat(self, msg) -> None:
        """Latch arm bit + mode from a PX4 (autopilot) heartbeat."""
        self._base_mode = int(msg.base_mode)
        self._custom_mode = int(msg.custom_mode)
        self._armed = bool(msg.base_mode & _ARMED)

    def _maybe_heartbeat(self) -> None:
        """Send a GCS heartbeat if `heartbeat_period` has elapsed (present as a GCS)."""
        now = self._clock()
        if now - self._last_heartbeat < self._heartbeat_period:
            return
        self._last_heartbeat = now
        msg = self._mav.heartbeat_encode(_M.MAV_TYPE_GCS, _INVALID, 0, 0, 0)
        self._transport.send(msg.pack(self._mav))
