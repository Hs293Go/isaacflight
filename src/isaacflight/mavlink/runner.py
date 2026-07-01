"""Px4LockstepRunner: the concrete single-vehicle SITL loop (kernel LockstepRunner).

Drives ONE vehicle from a `Px4Backend`: read State -> run sensors -> feed the backend ->
`backend.actuation()` (the timeout-aware lockstep exchange) -> airframe thrust -> apply
-> step physics. The blocking lockstep and its `LockstepTimeoutError` live HERE and, by
the kernel's two-runner split, cannot reach the vectorized trainer. Isaac-free: the
physics step is an injected callback, so the loop unit-tests with fakes + a loopback.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaacflight.actuation import Actuation
from isaacflight.runners import LockstepRunner

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from isaacflight.mavlink.offboard import Px4Commander
    from isaacflight.mavlink.px4_backend import Px4Backend
    from isaacflight.quadrotor import Quadrotor
    from isaacflight.sensors import Sensor
    from isaacflight.state import State
    from isaacflight.vehicle import Vehicle


class Px4LockstepRunner(LockstepRunner):
    """Single-vehicle SITL stepper: Vehicle + Sensors + airframe from a `Px4Backend`."""

    def __init__(
        self,
        *,
        vehicle: Vehicle,
        airframe: Quadrotor,
        sensors: Sequence[Sensor],
        backend: Px4Backend,
        step_physics: Callable[[], None],
        dt: float,
        external_wrench: Callable[[State], tuple[torch.Tensor, torch.Tensor]]
        | None = None,
        commander: Px4Commander | None = None,
    ):
        """Wire the loop.

        Args:
            vehicle: the kernel `Vehicle` (reads State, applies Actuation).
            airframe: the `Quadrotor` -- PX4's `[-1,1]` -> per-rotor thrust + yaw.
            sensors: the `Sensor`s whose measurements feed the backend's HIL stream.
            backend: the `Px4Backend` (the autopilot round-trip).
            step_physics: advance the sim one step (injected -> keeps this Isaac-free).
            dt: control timestep [s].
            external_wrench: optional `(state) -> (force, torque)` added to the airframe
                wrench BEFORE the physics step -- a soft ground contact the IMU then
                measures as a real force, unlike a pose clamp that spikes it.
            commander: optional offboard `Px4Commander` -- the OUTER loop. Ticked once
                per step (after the HIL apply) with the current state + sim time, so it
                streams setpoints and drives the arm/OFFBOARD handshake at the lockstep
                cadence. None for the plain HIL path (PX4 flown by a GCS/AUTO instead).
        """
        self._vehicle = vehicle
        self._airframe = airframe
        self._sensors = list(sensors)
        self._backend = backend
        self._step_physics = step_physics
        self._dt = dt
        self._external_wrench = external_wrench
        self._commander = commander
        self._step = 0

    def start(self, timeout: float = 10.0) -> bool:
        """Wait for PX4's first heartbeat before the first lockstep step."""
        return self._backend.wait_ready(timeout)

    def step(self) -> None:
        """One SITL step: sensors -> backend -> airframe force-at-links -> physics."""
        # Read BEFORE commit: read_state finite-diffs accel against the velocity latched
        # LAST step, so a physics step sits between the latch and this read. Committing
        # first (no physics between) makes accel identically 0 -- the IMU then reads a
        # constant at-rest force, so PX4's EKF height/velocity diverges. (Verified: its
        # vz tracks the true vz to +/-0.02 m/s only with this ordering.)
        state = self._vehicle.read_state()
        self._vehicle.commit_step()
        for sensor in self._sensors:
            meas = sensor.update(state, self._dt)
            if meas is not None:
                self._backend.update_sensor(sensor.sensor_type, meas)
        self._backend.update_state(state)

        actuation = self._backend.actuation()  # blocks for PX4 (timeout-aware)
        if actuation.rotor is not None:
            # Force-at-links (same path as the RL airframe): PX4's [-1,1] -> the motor's
            # per-rotor thrust + yaw couple, applied at the rotor links + the body
            # (plus any external wrench on the body).
            thrust, yaw = self._airframe.thrusts(actuation.rotor, self._dt)
            body_torque = torch.zeros((*thrust.shape[:-1], 3), device=thrust.device)
            body_torque[..., 2] = yaw
            body_force = None
            if self._external_wrench is not None:  # e.g. soft ground contact + drag
                body_force, ext_torque = self._external_wrench(state)
                body_torque += ext_torque
            self._vehicle.apply_actuation(
                Actuation(
                    rotor_thrust=thrust, body_force=body_force, body_torque=body_torque
                )
            )
        else:
            self._vehicle.apply_actuation(actuation)

        # Offboard outer loop: stream the pilot's setpoint + advance the arm/OFFBOARD
        # FSM at the sim-step cadence (so OFFBOARD stays alive in sim time, lockstep).
        # Uses the state read this step; the command link is separate from the HIL link.
        if self._commander is not None:
            self._commander.update(state, self._step * self._dt)
        self._step += 1
        self._step_physics()
