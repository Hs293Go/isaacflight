"""ArticulationVehicle: the kernel `Vehicle` over an Isaac Lab `Articulation`.

Reads the batched ENU-FLU `State` from the articulation tensor view (root_pos_w,
root_quat_w, root_lin_vel_w, root_ang_vel_b) and applies `Actuation` — a rotor body
wrench via `set_external_force_and_torque` plus optional joint efforts. The free-flyer
racer uses only the rotor channel; an aerial manipulator adds arm joints. The rotor
read/apply path is proven in IDR's RacerEnv. This module duck-types the Articulation, so
it imports without `isaaclab`; only the DirectRLEnv runner needs the full install.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaacflight import conversions
from isaacflight.state import State
from isaacflight.vehicle import Vehicle

if TYPE_CHECKING:
    from collections.abc import Callable

    from isaaclab.assets import Articulation

    from isaacflight.actuation import Actuation

    # rotor command (N, n_rotors) -> body-FLU (force (N, 3), torque (N, 3))
    Plant = Callable[[torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class ArticulationVehicle(Vehicle):
    """Kernel `Vehicle` over an Isaac Lab `Articulation` (rotors + optional joints)."""

    def __init__(
        self,
        articulation: Articulation,
        env_origins: torch.Tensor,
        dt: float,
        body_name: str = "body",
        plant: Plant | None = None,
    ):
        """Wrap an `Articulation`.

        Args:
            articulation: the floating-base vehicle articulation.
            env_origins: (N, 3) per-env world origins (scene.env_origins); subtracted to
                give env-local ENU position.
            dt: physics dt, used to finite-difference linear acceleration.
            body_name: the base rigid body that rotor wrenches are applied to.
            plant: maps the rotor channel (N, n_rotors) -> body-FLU force/torque (the
                rotor->wrench model). `isaacflight.QuadrotorPlant` reads the channel as
                per-rotor thrust [N] and allocates; swap Isaac Lab's contrib
                Thruster in for motor lag. None leaves the rotor channel unused.
        """
        self._art = articulation
        self._env_origins = env_origins
        self._dt = dt
        self._plant = plant
        self._body_id = articulation.find_bodies(body_name)[0]
        self._prev_vel = torch.zeros_like(articulation.data.root_lin_vel_w)

    def read_state(self) -> State:
        """Read the batched ENU-FLU `State` (PURE; call `commit_step` 1x/step).

        The runner reads state several times per step (dones / rewards / obs), so this
        is side-effect-free. Acceleration is finite-differenced against the velocity
        latched by `commit_step` in `_pre_physics_step`, a clean one-step accel that is
        identical across the repeated post-physics reads.
        """
        d = self._art.data
        acc = (d.root_lin_vel_w - self._prev_vel) / self._dt
        # position/attitude/accel are fresh tensors (subtraction / fancy-index / arith);
        # the two velocities are raw views into the data buffer, so clone them -- a
        # snapshotted State must not mutate when later physics updates the buffer.
        return State(
            position=d.root_pos_w - self._env_origins,
            attitude=conversions.quat_wxyz_to_xyzw(d.root_quat_w),
            linear_velocity=d.root_lin_vel_w.clone(),
            angular_velocity=d.root_ang_vel_b.clone(),
            linear_acceleration=acc,
        )

    def commit_step(self) -> None:
        """Latch current velocity as the next accel baseline (pre-physics, 1x/step)."""
        self._prev_vel = self._art.data.root_lin_vel_w.clone()

    def apply_actuation(self, actuation: Actuation) -> None:
        """Apply the rotor wrench (via the plant) and any joint efforts/positions."""
        if actuation.wrench is not None:  # direct body-FLU wrench (effectiveness model)
            force, torque = actuation.wrench
            self._art.set_external_force_and_torque(
                force.unsqueeze(1), torque.unsqueeze(1), body_ids=self._body_id
            )
        if actuation.rotor is not None and self._plant is not None:
            force, torque = self._plant(actuation.rotor)
            self._art.set_external_force_and_torque(
                force.unsqueeze(1), torque.unsqueeze(1), body_ids=self._body_id
            )
        if actuation.joint_effort is not None:
            self._art.set_joint_effort_target(actuation.joint_effort)
        if actuation.joint_position is not None:
            self._art.set_joint_position_target(actuation.joint_position)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear the finite-difference accel history for the given envs.

        Pose/velocity writes (the reset distribution) are the Task/runner's job via the
        tensor write API; this just keeps the first post-reset acceleration read clean.
        """
        if env_ids is None:
            self._prev_vel.zero_()
        else:
            self._prev_vel[env_ids] = 0.0
