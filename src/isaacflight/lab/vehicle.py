"""ArticulationVehicle: the kernel `Vehicle` over an Isaac Lab `Articulation`.

Reads the batched ENU-FLU `State` from the articulation tensor view (root_pos_w,
root_quat_w, root_lin_vel_w, root_ang_vel_b) and applies `Actuation` — a rotor body
wrench via the permanent wrench composer plus optional joint efforts. The free-flyer
racer uses only the rotor channel; an aerial manipulator adds arm joints. The rotor
read/apply path is proven in IDR's RacerEnv. This module duck-types the Articulation, so
it imports without `isaaclab`; only the DirectRLEnv runner needs the full install.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaacflight import conversions, so3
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
        rotor_xy: tuple[torch.Tensor, torch.Tensor] | None = None,
        rotor_axis: torch.Tensor | None = None,
        payload_body_name: str | None = None,
        winch_joint_name: str | None = None,
        minimum_cable_length: float = 0.0,
    ):
        """Wrap an `Articulation`.

        Args:
            articulation: the floating-base vehicle articulation.
            env_origins: (N, 3) per-env world origins (scene.env_origins); subtracted to
                give env-local ENU position.
            dt: physics dt, used to finite-difference linear acceleration.
            body_name: the base rigid body that rotor wrenches are applied to.
            plant: optional `rotor`-channel (N, n_rotors) -> body-FLU (force, torque)
                callable -- the deprecated lumped single-body fallback. None (default)
                leaves it unused; the favored path is `rotor_thrust` (force-at-links).
            rotor_xy: optional airframe (rotor_x, rotor_y) [m]; if given, assert the USD
                rotor-link order matches it on init (catches a silent link reorder that
                would scramble force-at-links roll/pitch/yaw).
            payload_body_name: the slung payload link (a `PayloadCfg` rig composed by
                `isaacflight.lab.slung`); enables the `State` payload fields, the
                `payload_force` channel, and `tension()`. None = no rig.
            winch_joint_name: optional prismatic joint whose position is cable
                extension. Enables the active-cable fields on ``State``.
            minimum_cable_length: rigid baseline added to prismatic extension [m].
        """
        self._art = articulation
        self._env_origins = env_origins
        self._dt = dt
        self._plant = plant
        self._body_id = articulation.find_bodies(body_name)[0]
        self._payload_id = (
            articulation.find_bodies(payload_body_name)[0]
            if payload_body_name is not None
            else None
        )
        self._winch_id = (
            articulation.find_joints(winch_joint_name)[0]
            if winch_joint_name is not None
            else None
        )
        self._minimum_cable_length = float(minimum_cable_length)
        self._rotor_axis = (
            torch.tensor([0.0, 0.0, 1.0], device=env_origins.device)
            if rotor_axis is None
            else rotor_axis.to(env_origins)
        )
        if self._winch_id is not None and len(self._winch_id) != 1:
            raise ValueError(
                f"winch joint '{winch_joint_name}' resolved to "
                f"{len(self._winch_id)} DOFs"
            )
        # Force-at-links (favored): apply each rotor's thrust at its rotor link, so
        # PhysX forms the r x F roll/pitch -- no manual moment-arm mixing. Resolve the
        # rotor-link body_ids (multi-body USD); the combined [rotor links..., base body]
        # ids let one batch call carry the per-rotor forces + the base-body yaw couple.
        # Empty -> single body, only the lumped fallback is available.
        rotor_ids = articulation.find_bodies("rotor.*")[0]
        self._link_ids = (
            list(rotor_ids) + list(self._body_id) if len(rotor_ids) else None
        )
        self._rotor_joint_ids: list[int] = []
        for rotor_id in rotor_ids:
            rotor_name = articulation.body_names[int(rotor_id)]
            suffix = rotor_name.removeprefix("rotor")
            joint_ids = articulation.find_joints(f"joint{suffix}")[0]
            if len(joint_ids) == 1:
                self._rotor_joint_ids.append(int(joint_ids[0]))
        if rotor_xy is not None and self._link_ids is not None:
            self._assert_rotor_order(rotor_xy)
        self._prev_vel = torch.zeros_like(articulation.data.root_lin_vel_w)

    def read_state(self) -> State:
        """Read the batched ENU-FLU `State` (PURE; call `commit_step` 1x/step).

        The runner reads state several times per step (dones / rewards / obs), so this
        is side-effect-free. Acceleration is finite-differenced against the velocity
        latched by `commit_step` in `_pre_physics_step`, a clean one-step accel that is
        identical across the repeated post-physics reads.
        """
        d = self._art.data
        bid = self._body_id[0]
        body_pos = d.body_pos_w[:, bid]
        body_quat = d.body_quat_w[:, bid]
        body_linear_velocity = d.body_lin_vel_w[:, bid]
        body_attitude = conversions.quat_wxyz_to_xyzw(body_quat)
        body_angular_velocity = so3.quat_rotate(
            so3.quat_conjugate(body_attitude), d.body_ang_vel_w[:, bid]
        )
        acc = (body_linear_velocity - self._prev_vel) / self._dt
        payload_pos = payload_vel = None
        if self._payload_id is not None:
            pid = self._payload_id[0]
            payload_pos = d.body_pos_w[:, pid] - self._env_origins
            payload_vel = d.body_lin_vel_w[:, pid].clone()
        cable_length = cable_velocity = None
        if self._winch_id is not None:
            jid = self._winch_id[0]
            cable_length = d.joint_pos[:, jid].clone() + self._minimum_cable_length
            cable_velocity = d.joint_vel[:, jid].clone()
        # position/attitude/accel are fresh tensors (subtraction / fancy-index / arith);
        # the two velocities are raw views into the data buffer, so clone them -- a
        # snapshotted State must not mutate when later physics updates the buffer.
        return State(
            position=body_pos - self._env_origins,
            attitude=body_attitude,
            linear_velocity=body_linear_velocity.clone(),
            angular_velocity=body_angular_velocity,
            linear_acceleration=acc,
            payload_position=payload_pos,
            payload_velocity=payload_vel,
            cable_length=cable_length,
            cable_velocity=cable_velocity,
        )

    @property
    def winch_joint_id(self) -> int:
        """Prismatic winch DOF index inside the articulation."""
        if self._winch_id is None:
            raise ValueError("no active winch joint configured")
        return int(self._winch_id[0])

    @property
    def rotor_joint_ids(self) -> tuple[int, ...]:
        """Rotor revolute DOFs ordered exactly like the force-at-links rotor tensor."""
        return tuple(self._rotor_joint_ids)

    def commit_step(self) -> None:
        """Latch current velocity as the next accel baseline (pre-physics, 1x/step)."""
        bid = self._body_id[0]
        self._prev_vel = self._art.data.body_lin_vel_w[:, bid].clone()

    def apply_actuation(self, actuation: Actuation) -> None:
        """Apply the rotor forces/wrench and any joint efforts/positions."""
        if actuation.rotor_thrust is not None and self._link_ids is not None:
            # Favored -- force-at-links: +z thrust at each rotor link (PhysX forms the
            # r x F roll/pitch + collective) and the yaw couple on the base body, in one
            # batch set_forces_and_torques over [rotor links..., base body].
            t = actuation.rotor_thrust
            n = t.shape[-1]
            forces = t.new_zeros((*t.shape[:-1], len(self._link_ids), 3))
            forces[..., :n, :] = t[..., None] * self._rotor_axis
            torques = forces.new_zeros(forces.shape)
            if actuation.body_force is not None:
                forces[..., n, :] = actuation.body_force  # COM body force (drag/ground)
            if actuation.body_torque is not None:
                torques[..., n, :] = actuation.body_torque  # yaw couple on the body
            self._art.permanent_wrench_composer.set_forces_and_torques(
                forces, torques, body_ids=self._link_ids
            )
        if actuation.wrench is not None:  # direct body-FLU wrench (effectiveness model)
            force, torque = actuation.wrench
            self._art.permanent_wrench_composer.set_forces_and_torques(
                force.unsqueeze(1), torque.unsqueeze(1), body_ids=self._body_id
            )
        if actuation.rotor is not None and self._plant is not None:
            force, torque = self._plant(actuation.rotor)
            self._art.permanent_wrench_composer.set_forces_and_torques(
                force.unsqueeze(1), torque.unsqueeze(1), body_ids=self._body_id
            )
        if actuation.payload_force is not None and self._payload_id is not None:
            # ENU WORLD force at the payload COM (wind drag). A separate composer call:
            # `is_global` differs from the link-local rotor call above, and the two
            # write disjoint (env, body) slots so they compose, not overwrite.
            self._art.permanent_wrench_composer.set_forces_and_torques(
                actuation.payload_force.unsqueeze(1),
                body_ids=self._payload_id,
                is_global=True,
            )
        if actuation.joint_effort is not None:
            self._art.set_joint_effort_target(actuation.joint_effort)
        if actuation.joint_position is not None:
            self._art.set_joint_position_target(actuation.joint_position)

    def tension(self) -> torch.Tensor:
        """(N,) tether tension [N]: the incoming-joint wrench at the payload link."""
        if self._payload_id is None:
            raise ValueError("no payload rig (payload_body_name was not set)")
        pid = self._payload_id[0]
        return self._art.data.body_incoming_joint_wrench_b[:, pid, :3].norm(dim=-1)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Clear the finite-difference accel history for the given envs.

        Pose/velocity writes (the reset distribution) are the Task/runner's job via the
        tensor write API; this just keeps the first post-reset acceleration read clean.
        """
        if env_ids is None:
            self._prev_vel.zero_()
        else:
            self._prev_vel[env_ids] = 0.0

    def _assert_rotor_order(self, rotor_xy: tuple[torch.Tensor, torch.Tensor]) -> None:
        """Verify the USD rotor-link order matches the airframe's (rotor_x, rotor_y).

        Force-at-links applies thrust[i] at rotor link i, and yaw_signs + the action are
        indexed the same way; a USD link reorder would SILENTLY scramble roll/pitch/yaw.
        Compare the resolved links' body-frame (x, y) to the expected offsets (env 0;
        identical across envs). Best-effort -- skipped if the body pose isn't ready.
        """
        if self._link_ids is None:
            return
        try:
            d = self._art.data
            rotor_ids = self._link_ids[:-1]  # link_ids = [rotor links..., base body]
            body_id = self._body_id[0]
            off_w = d.body_pos_w[0, rotor_ids] - d.body_pos_w[0, body_id]  # world
            if off_w.norm() < 1e-4:
                return  # body pose not populated yet -- skip
            q = conversions.quat_wxyz_to_xyzw(d.body_quat_w[0, body_id])
            q = q.unsqueeze(0).expand(off_w.shape[0], 4)  # broadcast the base-body quat
            off_b = so3.quat_rotate(so3.quat_conjugate(q), off_w)  # into body frame
        except (AttributeError, IndexError, RuntimeError):
            return  # can't read the structure here -- skip the check
        want = torch.stack([rotor_xy[0].to(off_b), rotor_xy[1].to(off_b)], dim=-1)
        if not torch.allclose(off_b[:, :2], want, atol=0.02):
            got = [[round(v, 4) for v in p] for p in off_b[:, :2].tolist()]
            exp = [[round(v, 4) for v in p] for p in want.tolist()]
            raise ValueError(
                f"rotor-link order mismatch: USD links' body-frame (x, y) {got} do not "
                f"match the airframe rotor offsets {exp} (within 2 cm). The link order "
                "must match the airframe geometry / action order."
            )
