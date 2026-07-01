"""Offboard control: a Pilot streams setpoints and a session drives PX4 into OFFBOARD.

The outer command loop atop the HIL plant loop. Three pieces:

- **`Pilot`** -- the inverse of a `Backend`: `Backend` reads PX4's actuator (PX4 -> us);
  a `Pilot` produces a setpoint (us -> PX4). The seam a trajectory generator, a
  geometric controller, or an RL policy plugs into -- and the same object that flies
  offboard-SITL later flies real hardware (sim2real).
- **`OffboardSession`** -- the entry state machine. PX4 refuses OFFBOARD (and refuses to
  arm in it) unless a setpoint stream is ALREADY arriving at >=2 Hz for >=1 s, so it
  pre-streams first, THEN requests OFFBOARD, confirms via the heartbeat `custom_mode`,
  and arms (retrying -- arm is TEMPORARILY_REJECTED until the EKF settles). Streaming
  never stops from pre-stream onward, or PX4 fails safe on `COM_OF_LOSS_T`.
- **`Px4Commander`** -- composes link + pilot + session; the runner ticks `update` once
  per sim step, so the stream cadence is the (lockstep) sim step -- >=2 Hz in *sim time*
  regardless of wall clock. Loopback-testable with a fake PX4 (no Isaac, no autopilot).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

import torch

from isaacflight.mavlink import px4_commands

if TYPE_CHECKING:
    from isaacflight.mavlink.command_link import LinkStatus, Px4CommandLink
    from isaacflight.mavlink.setpoints import AttitudeTarget, PositionTarget
    from isaacflight.state import State

_PX4_MAIN_MODE_OFFBOARD = 6  # px4_custom_mode.main_mode; byte 2 of custom_mode

# FSM states (also the `state` string surfaced for logging/tests).
_PRE_STREAM = "pre_stream"
_REQUEST_OFFBOARD = "request_offboard"
_ARM = "arm"
_TRACK = "track"


def _is_offboard(custom_mode: int) -> bool:
    """True if PX4's packed `custom_mode` reports OFFBOARD (main-mode byte == 6)."""
    return (custom_mode >> 16) & 0xFF == _PX4_MAIN_MODE_OFFBOARD


class Pilot(ABC):
    """Produces an offboard setpoint each step (the inverse of a `Backend`)."""

    @abstractmethod
    def setpoint(self, state: State, t: float) -> PositionTarget | AttitudeTarget:
        """Return the setpoint to stream given the latest `state` and sim time `t`."""
        ...


class HoverPilot(Pilot):
    """Hold a fixed ENU position + heading -- the simplest offboard validation pilot."""

    def __init__(self, position, yaw: float = 0.0):
        """Args: position: (3,) ENU target [m]; yaw: ENU heading [rad]."""
        self._position = position
        self._yaw = yaw

    def setpoint(self, state: State, t: float) -> PositionTarget:
        """Command the fixed hover pose (state/time-independent)."""
        from isaacflight.mavlink.setpoints import PositionTarget

        return PositionTarget(position=self._position, yaw=self._yaw)


class WaypointPilot(Pilot):
    """Fly a fixed sequence of ENU position waypoints, advancing on settled arrival.

    Streams the current waypoint as a `PositionTarget`; advances to the next once the
    vehicle has stayed within `tolerance` of it for `min_dwell_steps` consecutive steps
    (so it settles at each corner rather than cutting it). Holds the last waypoint, or
    cycles back to the first if `loop`. Reads `state.position[0]` (single env, ENU).
    """

    def __init__(
        self,
        waypoints: torch.Tensor,
        *,
        yaw: float | None = 0.0,
        tolerance: float = 0.2,
        min_dwell_steps: int = 0,
        loop: bool = False,
    ):
        """Wire the route.

        Args:
            waypoints: (N, 3) ENU positions [m] (N >= 1), on the state's device.
            yaw: fixed ENU heading [rad], or None to hold PX4's current heading.
            tolerance: arrival radius [m] that counts as "at" a waypoint.
            min_dwell_steps: consecutive in-tolerance steps required before advancing.
            loop: cycle back to waypoint 0 after the last (else hold the last).
        """
        self._waypoints = waypoints
        self._yaw = yaw
        self._tolerance = tolerance
        self._min_dwell = min_dwell_steps
        self._loop = loop
        self._idx = 0
        self._within = 0  # consecutive steps within tolerance of the current waypoint

    @property
    def index(self) -> int:
        """Index of the waypoint currently commanded."""
        return self._idx

    @property
    def num_waypoints(self) -> int:
        """Total waypoints in the route."""
        return len(self._waypoints)

    @property
    def done(self) -> bool:
        """True once settled at the final waypoint (never True when looping)."""
        last = self._idx == self.num_waypoints - 1
        return last and not self._loop and self._within >= max(1, self._min_dwell)

    def setpoint(self, state: State, t: float) -> PositionTarget:
        """Return the current waypoint; advance once settled within tolerance."""
        from isaacflight.mavlink.setpoints import PositionTarget

        target = self._waypoints[self._idx]
        within = bool(torch.linalg.norm(state.position[0] - target) <= self._tolerance)
        self._within = self._within + 1 if within else 0
        can_advance = self._loop or self._idx < self.num_waypoints - 1
        if within and self._within >= self._min_dwell and can_advance:
            self._idx = (self._idx + 1) % self.num_waypoints
            self._within = 0
        return PositionTarget(position=target, yaw=self._yaw)


class RatePilot(Pilot):
    """Body-rate + thrust setpoints (`SET_ATTITUDE_TARGET`) -- the racing/RL primitive.

    PX4's RATE loop is the ONLY PX4 controller in the loop; the outer loop lives HERE --
    exactly where a policy (state -> body-rate + collective) plugs in. A stand-in
    stabilizer fills that seat: a P law levels roll/pitch, a PD law holds
    altitude via collective thrust, and yaw spins at a commanded rate -- enough to fly
    and to show PX4 tracking our body rates. Body rate is FLU (the `AttitudeTarget`
    converts FLU -> FRD at the wire); thrust is normalized collective [0, 1].
    """

    def __init__(
        self,
        *,
        target_alt: float,
        hover_thrust: float = 0.5,
        yaw_rate: float = 0.0,
        kp_att: float = 5.0,
        kp_alt: float = 0.2,
        kd_alt: float = 0.15,
        device: str = "cpu",
    ):
        """Wire the stand-in stabilizer.

        Args:
            target_alt: altitude to hold [m, ENU up].
            hover_thrust: normalized collective at hover (~weight/max; iris ~ 0.5).
            yaw_rate: commanded body yaw-rate [rad/s] (0 holds heading; nonzero spins).
            kp_att: P gain, roll/pitch angle [rad] -> leveling body-rate [rad/s].
            kp_alt: P gain, altitude error [m] -> collective.
            kd_alt: D gain, vertical velocity [m/s] -> collective (damps the climb).
            device: device for the emitted body-rate tensor (match the vehicle).
        """
        self._alt = target_alt
        self._hover = hover_thrust
        self._yaw_rate = yaw_rate
        self._kp_att = kp_att
        self._kp_alt = kp_alt
        self._kd_alt = kd_alt
        self._device = device

    def setpoint(self, state: State, t: float) -> AttitudeTarget:
        """Level roll/pitch, hold altitude on collective, spin yaw at the command."""
        from isaacflight import conversions
        from isaacflight.mavlink.setpoints import AttitudeTarget

        roll, pitch, _ = conversions.quat_xyzw_to_euler_xyz(state.attitude[0]).tolist()
        z = float(state.position[0, 2])
        vz = float(state.linear_velocity[0, 2])
        thrust = self._hover + self._kp_alt * (self._alt - z) - self._kd_alt * vz
        thrust = min(1.0, max(0.0, thrust))
        body_rate = torch.tensor(
            [-self._kp_att * roll, -self._kp_att * pitch, self._yaw_rate],
            device=self._device,
        )
        return AttitudeTarget(body_rate=body_rate, thrust=thrust)


class OffboardSession:
    """Drive PX4 into armed OFFBOARD: pre-stream -> request -> confirm -> arm -> track.

    See the module docstring for the entry precondition; states are the `state` strings.
    """

    def __init__(
        self,
        link: Px4CommandLink,
        *,
        prestream_steps: int = 250,
        retry_steps: int = 50,
    ):
        """Wire the FSM.

        Args:
            link: the command link (sends offboard-mode / arm, reports status).
            prestream_steps: setpoints to stream before requesting OFFBOARD (>=1 s;
                250 @ 250 Hz). The commander streams one per step before `update`.
            retry_steps: steps between resends of the offboard-mode / arm command while
                waiting for each to take (arm is rejected until the EKF settles).
        """
        self._link = link
        self._prestream_steps = prestream_steps
        self._retry_steps = retry_steps
        self._state = _PRE_STREAM
        self._streamed = 0
        self._last_cmd = 0

    @property
    def state(self) -> str:
        """Current FSM state (`pre_stream`/`request_offboard`/`arm`/`track`)."""
        return self._state

    @property
    def ready(self) -> bool:
        """True once armed + in OFFBOARD (the terminal `track` state)."""
        return self._state == _TRACK

    def update(self, status: LinkStatus, step: int) -> None:
        """Advance the FSM one step from the latest link `status` (sends cmds as due).

        The caller must have already streamed this step's setpoint (the stream is the
        precondition PX4 checks). `step` is the monotonic sim-step index.
        """
        if self._state == _PRE_STREAM:
            self._streamed += 1
            if self._streamed >= self._prestream_steps:
                self._state = _REQUEST_OFFBOARD
                self._send(px4_commands.offboard_mode(), step)
        elif self._state == _REQUEST_OFFBOARD:
            if _is_offboard(status.custom_mode):
                self._state = _ARM
                self._send(px4_commands.arm(), step)
            elif step - self._last_cmd >= self._retry_steps:
                self._send(px4_commands.offboard_mode(), step)
        elif self._state == _ARM:
            if status.armed:
                self._state = _TRACK
            elif step - self._last_cmd >= self._retry_steps:
                self._send(px4_commands.arm(), step)
        # _TRACK: terminal -- the commander keeps streaming the pilot's setpoint.

    def _send(self, command: tuple[int, list[float]], step: int) -> None:
        """Send a `(cmd, params)` tuple and latch the step for retry pacing."""
        self._link.send_command(*command)
        self._last_cmd = step


class Px4Commander:
    """The offboard commander: stream the pilot's setpoint + drive the entry FSM.

    Ticked once per sim step by the runner (the inverse role to `Px4Backend`). The
    stream cadence is the sim step, so OFFBOARD stays alive in sim time under lockstep.
    """

    def __init__(
        self,
        link: Px4CommandLink,
        pilot: Pilot,
        *,
        prestream_steps: int = 250,
        retry_steps: int = 50,
    ):
        """Compose the link, pilot, and a fresh `OffboardSession`."""
        self._link = link
        self._pilot = pilot
        self._session = OffboardSession(
            link, prestream_steps=prestream_steps, retry_steps=retry_steps
        )
        self._step = 0
        self._status: LinkStatus | None = None

    @property
    def state(self) -> str:
        """The session's FSM state (for logging)."""
        return self._session.state

    @property
    def ready(self) -> bool:
        """True once armed + tracking in OFFBOARD."""
        return self._session.ready

    @property
    def last_status(self) -> LinkStatus | None:
        """The `LinkStatus` from the most recent `update` (commander owns pumping)."""
        return self._status

    def update(self, state: State, t: float) -> None:
        """One step: stream the pilot's setpoint, pump the link, advance the FSM."""
        self._link.send_setpoint(self._pilot.setpoint(state, t))
        self._status = self._link.pump()
        self._session.update(self._status, self._step)
        self._step += 1
