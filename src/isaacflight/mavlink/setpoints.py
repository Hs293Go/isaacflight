"""PX4 offboard setpoint messages: typed, frame-safe, with a DERIVED type_mask.

The offboard commander streams these so PX4's controllers track our reference (position,
velocity, attitude, or body-rate + thrust) -- the outer loop atop the HIL plant loop.
Two message families:

- `PositionTarget`  -> `SET_POSITION_TARGET_LOCAL_NED` (MAV_FRAME_LOCAL_NED)
- `AttitudeTarget`  -> `SET_ATTITUDE_TARGET`

Two design choices kill the two classic offboard footguns:

1. **Derived `type_mask`.** MAVLink's `type_mask` is an *ignore* mask -- a SET bit means
   "ignore this field", and hand-writing it is the single most common offboard bug. Here
   every field is `Optional`; the mask is *computed* from which fields are set, so a
   position-only target automatically ignores velocity/accel/yaw_rate.
2. **One frame convention.** Author in kernel-native ENU-FLU; the wire is NED-FRD. The
   conversion reuses the SAME `conversions` helpers the HIL sensors use (verified to
   machine-eps), so setpoints and sensors can't drift apart. NED only touches `encode`.

`encode` takes a pymavlink encoder + the target ids and returns packed bytes -- so it
round-trips through a loopback with no PX4 (see `tests/test_setpoints.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

from pymavlink import mavutil

from isaacflight import conversions

if TYPE_CHECKING:
    import torch

_M = mavutil.mavlink
_FRAME_LOCAL_NED = _M.MAV_FRAME_LOCAL_NED


class _PosMask:
    """`SET_POSITION_TARGET_LOCAL_NED.type_mask` ignore bits (SET bit = ignore)."""

    # Explicit bit indices (mirroring hil.SensorBits) -- self-documenting and dialect-
    # independent. The force bit (9) stays 0: afx/afy/afz always mean acceleration here.
    POSITION = (1 << 0) | (1 << 1) | (1 << 2)  # 7    (x, y, z)
    VELOCITY = (1 << 3) | (1 << 4) | (1 << 5)  # 56   (vx, vy, vz)
    ACCEL = (1 << 6) | (1 << 7) | (1 << 8)  # 448  (afx, afy, afz)
    YAW = 1 << 10  # 1024
    YAW_RATE = 1 << 11  # 2048


class _AttMask:
    """`SET_ATTITUDE_TARGET.type_mask` ignore bits (SET bit = ignore field)."""

    RATES = (1 << 0) | (1 << 1) | (1 << 2)  # 7   (body roll/pitch/yaw rate)
    THRUST = 1 << 6  # 64
    ATTITUDE = 1 << 7  # 128


def _enu_yaw_to_ned(yaw: float) -> float:
    """ENU heading (CCW from East) -> NED heading (CW from North), wrapped [-pi, pi].

    `yaw_ned = pi/2 - yaw_enu`: ENU-yaw 0 faces +E == NED heading pi/2; ENU-yaw pi/2
    faces +N == NED heading 0. (Guarded vs `conversions.quat_aero_isaac` in the tests.)
    """
    ned = math.pi / 2.0 - yaw
    return math.atan2(math.sin(ned), math.cos(ned))


def _enu_vec_to_ned(v: torch.Tensor | None) -> tuple[float, float, float]:
    """(3,) ENU vector -> (north, east, down) floats; zeros if None (field ignored)."""
    if v is None:
        return 0.0, 0.0, 0.0
    north, east, down = conversions.vec_enu_ned(v).tolist()
    return north, east, down


@dataclass(frozen=True)
class PositionTarget:
    """Local position/velocity offboard setpoint (`SET_POSITION_TARGET_LOCAL_NED`).

    Author in ENU-FLU; only the set fields are commanded (the rest are marked IGNORE).
    Single-env: pass `(3,)` tensors (index `state[0]`). Frame -> NED at `encode`.
    """

    position: torch.Tensor | None = None  # (3,) ENU [m]
    velocity: torch.Tensor | None = None  # (3,) ENU [m/s]
    acceleration: torch.Tensor | None = None  # (3,) ENU [m/s^2]
    yaw: float | None = None  # ENU heading [rad]
    yaw_rate: float | None = None  # ENU yaw rate [rad/s]

    @property
    def type_mask(self) -> int:
        """Ignore-mask: a bit is SET for every field NOT provided."""
        mask = 0
        if self.position is None:
            mask |= _PosMask.POSITION
        if self.velocity is None:
            mask |= _PosMask.VELOCITY
        if self.acceleration is None:
            mask |= _PosMask.ACCEL
        if self.yaw is None:
            mask |= _PosMask.YAW
        if self.yaw_rate is None:
            mask |= _PosMask.YAW_RATE
        return mask

    def encode(
        self,
        mav,
        *,
        time_boot_ms: int = 0,
        target_system: int = 1,
        target_component: int = 1,
    ) -> bytes:
        """Pack a `SET_POSITION_TARGET_LOCAL_NED` (ENU-FLU -> NED at the wire)."""
        x, y, z = _enu_vec_to_ned(self.position)
        vx, vy, vz = _enu_vec_to_ned(self.velocity)
        afx, afy, afz = _enu_vec_to_ned(self.acceleration)
        yaw = _enu_yaw_to_ned(self.yaw) if self.yaw is not None else 0.0
        # NED heading runs opposite ENU yaw, so its rate is negated.
        yaw_rate = -self.yaw_rate if self.yaw_rate is not None else 0.0
        msg = mav.set_position_target_local_ned_encode(
            int(time_boot_ms),
            target_system,
            target_component,
            _FRAME_LOCAL_NED,
            self.type_mask,
            x,
            y,
            z,
            vx,
            vy,
            vz,
            afx,
            afy,
            afz,
            yaw,
            yaw_rate,
        )
        return msg.pack(mav)


@dataclass(frozen=True)
class AttitudeTarget:
    """Attitude/body-rate + thrust offboard setpoint (`SET_ATTITUDE_TARGET`).

    Author in ENU-FLU; only the set fields are commanded. `attitude`+`thrust` is the
    aggressive-flight primitive; `body_rate`+`thrust` is the racing/RL primitive. Frame
    -> NED-FRD at `encode` via the same `conversions` the HIL path uses.
    """

    attitude: torch.Tensor | None = None  # (4,) xyzw, ENU-FLU body->world
    body_rate: torch.Tensor | None = None  # (3,) FLU [rad/s]
    thrust: float | None = None  # collective [0, 1]

    @property
    def type_mask(self) -> int:
        """Ignore-mask: a bit is SET for every field NOT provided."""
        mask = 0
        if self.attitude is None:
            mask |= _AttMask.ATTITUDE
        if self.body_rate is None:
            mask |= _AttMask.RATES
        if self.thrust is None:
            mask |= _AttMask.THRUST
        return mask

    def encode(
        self,
        mav,
        *,
        time_boot_ms: int = 0,
        target_system: int = 1,
        target_component: int = 1,
    ) -> bytes:
        """Pack a `SET_ATTITUDE_TARGET` (ENU-FLU -> NED-FRD; quat to w,x,y,z order)."""
        if self.attitude is not None:
            qc = conversions.quat_aero_isaac(self.attitude).tolist()  # xyzw NED-FRD
            q = [qc[3], qc[0], qc[1], qc[2]]  # MAVLink wants (w, x, y, z)
        else:
            q = [1.0, 0.0, 0.0, 0.0]
        if self.body_rate is not None:
            roll_rate, pitch_rate, yaw_rate = conversions.vec_flu_frd(
                self.body_rate
            ).tolist()
        else:
            roll_rate = pitch_rate = yaw_rate = 0.0
        thrust = self.thrust if self.thrust is not None else 0.0
        msg = mav.set_attitude_target_encode(
            int(time_boot_ms),
            target_system,
            target_component,
            self.type_mask,
            q,
            roll_rate,
            pitch_rate,
            yaw_rate,
            thrust,
        )
        return msg.pack(mav)
