"""Reference tasks over the kernel `Task` contract. torch-native, batched.

A minimal `HoverTask` (hold a target ENU position) -- the smallest concrete Task that
exercises the whole composition (Vehicle read/apply, plant allocation, obs/reward/done).
IDR's `RaceCourse` is the racing instance; `PayloadTrackTask` flies the slung-payload
family (the LOAD tracks a ring in wind); an aerial-manipulation reach/grasp task comes
next. Kept torch-only (no isaaclab) so it imports/unit-tests without a sim boot.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from isaacflight import so3
from isaacflight.state import State
from isaacflight.task import Task


class HoverTask(Task):
    """Hold a target ENU position; obs = relative pose + velocities + attitude."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        target: tuple[float, float, float] = (0.0, 0.0, 1.5),
        bound: float = 8.0,
        floor: float = 0.1,
        alive: float = 0.5,
        pos_weight: float = 2.0,
        pos_scale: float = 0.8,
        vel_weight: float = 0.1,
        spin_weight: float = 0.05,
    ):
        """Configure the hover target, the out-of-bounds box, and the reward weights.

        Args:
            num_envs: env batch size.
            device: tensor device.
            target: ENU position to hold [m] (env-local).
            bound: terminate if more than `bound` m from target [m].
            floor: terminate if ENU z drops below `floor` m (ground hit).
            alive: per-step survival bonus (the anti-suicide term, see `reward`).
            pos_weight: weight on the bounded proximity bonus.
            pos_scale: tanh length scale of the proximity bonus [m] (smaller = sharper).
            vel_weight: weight on the linear-speed penalty.
            spin_weight: weight on the angular-speed penalty.
        """
        self._n = num_envs
        self._target = torch.tensor(target, device=device)
        self._bound = bound
        self._floor = floor
        self._alive = alive
        self._pos_weight = pos_weight
        self._pos_scale = pos_scale
        self._vel_weight = vel_weight
        self._spin_weight = spin_weight

    OBS_DIM = 13  # rel_pos(3) + lin_vel(3) + attitude(4) + ang_vel(3)

    def observation(self, state: State) -> torch.Tensor:
        """Relative position to target + world velocity + attitude + body rates."""
        rel = self._target - state.position
        return torch.cat(
            [rel, state.linear_velocity, state.attitude, state.angular_velocity], dim=-1
        )

    def reward(self, state: State) -> torch.Tensor:
        """Positive-dominant hover reward: alive + proximity bonus - velocity penalties.

        Deliberately NOT raw -distance. An all-negative reward plus episode
        termination makes *dying* optimal -- ending the episode stops the negative
        accumulation, and a terminated step does not bootstrap a future value. PPO
        duly learned to crash on spawn (mean episode length collapsed 227 -> ~52
        steps; "reward" rose only by dying sooner). The fix is the standard Isaac Lab
        quadcopter recipe: a bounded *positive* proximity bonus (steep near the target
        via tanh) plus a per-step alive bonus, so sustained hover at the target is the
        high-return strategy and a crash forfeits all that future reward. Light linear-
        and angular-speed penalties buy the anticipatory braking a tight hold needs
        (null position AND velocity together).
        """
        dist = torch.linalg.norm(self._target - state.position, dim=-1)
        speed = torch.linalg.norm(state.linear_velocity, dim=-1)
        spin = torch.linalg.norm(state.angular_velocity, dim=-1)
        proximity = 1.0 - torch.tanh(dist / self._pos_scale)  # (0,1], sharp near goal
        return (
            self._alive
            + self._pos_weight * proximity
            - self._vel_weight * speed
            - self._spin_weight * spin
        )

    def done(self, state: State) -> torch.Tensor:
        """Crashed if below the floor or outside the box around the target."""
        far = torch.linalg.norm(self._target - state.position, dim=-1) > self._bound
        grounded = state.position[..., 2] < self._floor
        return far | grounded

    def reset(self, env_ids: Any = None) -> None:
        """No task-internal episode state; the env writes the spawn pose."""
        _ = env_ids


# The canonical race course (ENU): a 4-gate diamond ahead of the (0,0,1.5) spawn, so
# the craft starts behind gate 0 and flies the loop. These gates are FROZEN -- the
# blessed race policy, race_demo, and the integration regression all use exactly this
# geometry; the *rules* below port isaacrace.course.RaceCourse. yaw is the ENU
# gate-facing heading (about +z). Public: demos/eval build their gate meshes from these.
DEFAULT_GATE_POS = ((2.0, 0.0, 1.5), (4.0, 2.0, 1.5), (2.0, 4.0, 1.5), (0.0, 2.0, 1.5))
DEFAULT_GATE_YAW = (0.0, 1.5707963, 3.1415927, -1.5707963)  # +x, +y, -x, -y

# IDR's 8-gate figure-8 (isaac-drone-racing examples/conf/track/figure8.yaml), converted
# NED -> ENU: pos [n,e,d] -> [e,n,-d]; yaw_enu = pi/2 - yaw_ned (IDR's normal is local
# +y where RaceTask's is local +x). Gates 1 and 5 share the (0,0) crossing of the 8.
# The conversion is pinned by IDR's own start_pos: "1 m behind gate 0" lands exactly at
# gate0 - 1.0 * normal0 (see the kernel test).
_PI, _PI_2 = 3.1415927, 1.5707963
FIGURE8_GATE_POS = (
    (-1.5, 1.5, 1.5),
    (0.0, 0.0, 1.5),
    (1.5, -1.5, 1.5),
    (3.0, 0.0, 1.5),
    (1.5, 1.5, 1.5),
    (0.0, 0.0, 1.5),
    (-1.5, -1.5, 1.5),
    (-3.0, 0.0, 1.5),
)
FIGURE8_GATE_YAW = (0.0, -_PI_2, 0.0, _PI_2, _PI, -_PI_2, _PI, _PI_2)


def _rotate_into_gate(yaw: torch.Tensor, xy: torch.Tensor) -> torch.Tensor:
    """Rotate a world XY vector into the gate frame (x-axis along the gate normal).

    R(-yaw) @ xy -- the inverse of the gate's yaw about +z; mirrors IDR's
    course_torch._angle_rotate_point(yaw, ., inverse=True).
    """
    c, s = torch.cos(yaw), torch.sin(yaw)
    rx = c * xy[..., 0] + s * xy[..., 1]
    ry = -s * xy[..., 0] + c * xy[..., 1]
    return torch.stack([rx, ry], dim=-1)


def _to_gate_frame(yaw: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Express a world ENU 3-vector in the gate frame (rotate xy by -yaw, keep z)."""
    return torch.cat([_rotate_into_gate(yaw, v[..., :2]), v[..., 2:3]], dim=-1)


def _wrap_to_pi(a: torch.Tensor) -> torch.Tensor:
    """Wrap angles (rad) to [-pi, pi]."""
    return (a + torch.pi) % (2 * torch.pi) - torch.pi


class RaceTask(Task):
    """Fly an ordered gate course; reward = closing-distance progress + gate bonus.

    A torch-native, batched port of `isaacrace.course.RaceCourse` (IDR), worked in the
    kernel-native ENU frame: each env tracks its next `target_gate`, scores the per-step
    closing distance to it, and on crossing the gate plane *within the window* banks a
    bonus and advances the target (the gate loops). Crash (ground / out-of-bounds / a
    gate collision) ends the episode with a negative `CRASH_REWARD` -- the penalty is on
    death, not on living, dodging the all-negative "suicide" mode (see `HoverTask`).
    """

    OBS_DIM = 16  # gate-frame: rel_pos(3) + vel(3) + roll/pitch/yaw_rel(3)
    #             + body_rates(3) + next_gate_rel(pos 3 + yaw 1)
    CRASH_REWARD = -10.0  # reward on crash; traces to IDR RaceCourse.CRASH_REWARD
    RATE_PENALTY = 0.001  # reward -= this * |body rates|; IDR RaceCourse.RATE_PENALTY

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        gate_pos: tuple[tuple[float, float, float], ...] = DEFAULT_GATE_POS,
        gate_yaw: tuple[float, ...] = DEFAULT_GATE_YAW,
        gate_size: float = 1.5,
        gate_bonus: float = 10.0,
        bound_xy: float = 10.0,
        bound_z: float = 6.0,
        collide_crash: bool = False,
        dist_back: float = 1.0,
        vel_bound: float = 0.5,
        tilt_bound: float = math.pi / 9,
        rate_bound: float = 0.1,
    ):
        """Build the gate geometry (ENU) and the per-env race state.

        Args:
            num_envs: env batch size.
            device: tensor device.
            gate_pos: ordered ENU gate centers [m].
            gate_yaw: per-gate ENU facing heading [rad] (gate normal = [cos, sin, 0]).
            gate_size: gate window full-width [m] (pass requires |pos - gate| < size/2).
            gate_bonus: reward banked per gate passed (the racing incentive). Default 10
                to match IDR's train.py; a weak bonus lets crashes dominate the return.
            bound_xy: |x|,|y| arena half-extent for out-of-bounds [m].
            bound_z: ceiling for out-of-bounds [m] (floor is z < 0).
            collide_crash: if True, crossing the gate's (infinite) plane OUTSIDE the
                window is a fatal collision (IDR's strict semantics). Default False for
                this course: that plane is an infinite "wall" the policy learns to
                avoid, so it never attempts a gate -- off-window crossings are no-ops
                here and the progress reward pulls the craft through the window instead.
            dist_back: spawn distance behind the target gate along -normal [m] (IDR).
            vel_bound: spawn DR -- uniform +/- on each ENU velocity component [m/s].
            tilt_bound: spawn DR -- uniform +/- on roll and pitch [rad].
            rate_bound: spawn DR -- uniform +/- on each body rate [rad/s].
        """
        self._n = num_envs
        dev = device
        self._gate_pos = torch.tensor(gate_pos, device=dev)  # (G, 3)
        self._gate_yaw = torch.tensor(gate_yaw, device=dev)  # (G,) ENU facing heading
        yaw = self._gate_yaw
        self._gate_normal = torch.stack(
            [yaw.cos(), yaw.sin(), torch.zeros_like(yaw)], dim=-1
        )  # (G, 3) ENU gate-facing unit normal
        self._num_gates = self._gate_pos.shape[0]
        self._gate_size = gate_size
        self._gate_bonus = gate_bonus
        self._bound_xy = bound_xy
        self._bound_z = bound_z
        self._collide_crash = collide_crash
        self._dist_back = dist_back
        self._vel_bound = vel_bound
        self._tilt_bound = tilt_bound
        self._rate_bound = rate_bound

        z = torch.zeros(num_envs, device=dev)
        self._target_gate = z.long()  # next gate to pass, per env
        self._gates_passed = z.long()  # per-episode count
        self._pos_old = torch.zeros((num_envs, 3), device=dev)  # latched in pre_step
        # transition caches (filled by post_step, read by reward/done)
        self._progress = z.clone()
        self._passed = z.bool()
        self._crashed = z.bool()

    def pre_step(self, state: State) -> None:
        """Latch the pre-physics ENU position for the closing-distance progress."""
        self._pos_old = state.position.clone()

    def post_step(self, state: State) -> None:
        """Score progress, detect gate pass/collision, advance target, flag crashes."""
        pos_new = state.position
        gp = self._gate_pos[self._target_gate]  # (n, 3)
        self._progress = torch.linalg.norm(
            self._pos_old - gp, dim=-1
        ) - torch.linalg.norm(pos_new - gp, dim=-1)

        passed, collided = self._gate_passed(self._pos_old, pos_new)
        self._passed = passed
        self._gates_passed += passed.long()
        self._target_gate = torch.where(
            passed, (self._target_gate + 1) % self._num_gates, self._target_gate
        )
        crashed = self._out_of_bounds(pos_new)
        if self._collide_crash:
            crashed |= collided
        self._crashed = crashed

    def _gate_passed(
        self, pos_old: torch.Tensor, pos_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(passed, collided): crossed the gate plane, inside / outside the window."""
        gp = self._gate_pos[self._target_gate]
        nrm = self._gate_normal[self._target_gate]
        proj_old = ((pos_old[..., :2] - gp[..., :2]) * nrm[..., :2]).sum(dim=-1)
        proj_new = ((pos_new[..., :2] - gp[..., :2]) * nrm[..., :2]).sum(dim=-1)
        crossed = (proj_old < 0) & (proj_new > 0)
        # The window lives in the GATE plane: lateral + vertical offsets in the gate
        # frame. (A world-axis box only matches for axis-aligned gates -- a yawed
        # gate's window would misclassify pass vs collide.)
        rel = _to_gate_frame(self._gate_yaw[self._target_gate], pos_new - gp)
        in_window = (rel[..., 1:].abs() < self._gate_size / 2).all(dim=-1)
        return crossed & in_window, crossed & ~in_window

    def _out_of_bounds(self, pos: torch.Tensor) -> torch.Tensor:
        """Below ground or outside the arena box (ENU)."""
        ground = pos[..., 2] < 0.0
        oob = (torch.abs(pos[..., 0:2]) > self._bound_xy).any(dim=-1) | (
            pos[..., 2] > self._bound_z
        )
        return ground | oob

    def observation(self, state: State) -> torch.Tensor:
        """Gate-frame state: pose + velocity rotated into the target-gate frame.

        Ported from IDR's course_torch.build_obs, ENU-native. Rotating into the target
        gate's frame makes the obs gate-INVARIANT, so one learned "thread the window"
        behaviour transfers to every gate (world-frame obs forced the policy to relearn
        it per gate orientation -- the mean_gates~1.7 cap). Layout (16): gate-frame rel
        position (3) + gate-frame velocity (3) + roll / pitch / gate-relative yaw (3) +
        body rates (3) + the next gate in this gate's frame (pos 3 + yaw 1).
        """
        tg = self._target_gate
        gp, gy = self._gate_pos[tg], self._gate_yaw[tg]
        nxt = (tg + 1) % self._num_gates

        rel = _to_gate_frame(gy, state.position - gp)
        vel = _to_gate_frame(gy, state.linear_velocity)

        euler = so3.quat_to_euler(state.attitude)  # roll, pitch, yaw (ENU heading)
        att = torch.stack(
            [euler[..., 0], euler[..., 1], _wrap_to_pi(euler[..., 2] - gy)], dim=-1
        )

        nxt_pos = _to_gate_frame(gy, self._gate_pos[nxt] - gp)
        nxt_yaw = _wrap_to_pi(self._gate_yaw[nxt] - gy)[..., None]
        return torch.cat(
            [rel, vel, att, state.angular_velocity, nxt_pos, nxt_yaw], dim=-1
        )

    def reward(self, state: State) -> torch.Tensor:
        """Progress + gate bonus - rate penalty; crash overrides with CRASH_REWARD."""
        spin = torch.linalg.norm(state.angular_velocity, dim=-1)
        base = (
            self._progress
            + self._gate_bonus * self._passed.float()
            - self.RATE_PENALTY * spin
        )
        return torch.where(self._crashed, base.new_tensor(self.CRASH_REWARD), base)

    def done(self, state: State) -> torch.Tensor:
        """Crashed (ground / out-of-bounds / collision); the loop never 'finishes'."""
        _ = state
        return self._crashed

    # -------------------------------------------------- public course geometry/state
    # (what race_demo / race_eval consume -- gate meshes, overlays, replay dumps)
    @property
    def gate_positions(self) -> torch.Tensor:
        """(G, 3) ordered ENU gate centers [m] (env-local)."""
        return self._gate_pos

    @property
    def gate_yaws(self) -> torch.Tensor:
        """(G,) per-gate ENU facing heading [rad]."""
        return self._gate_yaw

    @property
    def gate_size(self) -> float:
        """Gate window full-width [m]."""
        return self._gate_size

    @property
    def target_gate(self) -> torch.Tensor:
        """(num_envs,) index of each env's next gate."""
        return self._target_gate

    def metrics(self) -> dict[str, torch.Tensor]:
        """Per-env gates passed this episode (the headline racing diagnostic)."""
        return {"gates_passed": self._gates_passed.float()}

    def initial_state(self, env_ids: Any) -> dict[str, torch.Tensor]:
        """Spawn behind a random gate with randomized velocity / tilt / yaw / rates.

        IDR's training spawn (course_torch.sample_spawn): distribute starts across ALL
        gates every reset (target = that gate) so the policy practices the whole course,
        AND randomize the state -- full +/-pi yaw plus modest velocity, tilt, and body
        rates -- so it learns a heading-invariant gate approach, not just the clean
        origin->gate-0 line. Without varied starts the gate-frame obs cannot pay off.
        Returns env-local ENU spawn; velocities are WORLD-frame (what the runner writes
        via write_root_velocity_to_sim). Bounds trace to IDR's RandomSpawnConfig.
        """
        dev = self._gate_pos.device
        n = int(env_ids.shape[0]) if torch.is_tensor(env_ids) else len(env_ids)
        g = torch.randint(0, self._num_gates, (n,), device=dev)
        self._target_gate[env_ids] = g  # head through the gate just ahead of the spawn
        pos = self._gate_pos[g] - self._dist_back * self._gate_normal[g]

        def u(*shape: int) -> torch.Tensor:
            return torch.rand(shape, device=dev) * 2.0 - 1.0  # uniform [-1, 1)

        rpy = torch.stack(
            [u(n) * self._tilt_bound, u(n) * self._tilt_bound, u(n) * torch.pi], dim=-1
        )
        return {
            "position": pos,
            "attitude": so3.euler_to_quat(rpy),  # xyzw
            "linear_velocity": u(n, 3) * self._vel_bound,
            "angular_velocity": u(n, 3) * self._rate_bound,
        }

    def reset(self, env_ids: Any = None) -> None:
        """Reset per-episode race state (target gate, count, caches) for `env_ids`."""
        idx = slice(None) if env_ids is None else env_ids
        self._target_gate[idx] = 0
        self._gates_passed[idx] = 0
        self._progress[idx] = 0.0
        self._passed[idx] = False
        self._crashed[idx] = False


class PayloadTrackTask(Task):
    """THE SLUNG PAYLOAD tracks a circle in wind; the drone is only the actuator.

    The RL counterpart to `examples/slung_track.py`'s classical cascade -- same ring
    geometry, same metric names, so the two report one table. The env composes the
    `PayloadCfg` rig and this task reads the `State` payload fields: observation and
    reward center on the PAYLOAD, decomposed MPCC-style about the ring (contouring off
    the ring vs along-path lag -- the `PerceptionTrackTask` recipe from
    getting-started/rl, re-aimed at the load). Wind is deliberately UNOBSERVED: the
    policy must infer the disturbance from the payload's response (a privileged
    "critic" obs group carrying the wind state is the documented extension). Spawns
    put the payload ON the ring at a random phase, hanging at rest below a co-moving
    drone (the runner zeroes the cable joints, so drone-above-ring IS that hang).
    """

    # rel_ref(3) + ref_vel(3) + ref_acc(3) + payload_vel(3) + cable(3) + drone_vel(3)
    # + attitude(4) + ang_vel(3): the payload tracking triplet + feed-forward, the
    # unit cable direction (the swing state), and the drone's own rigid-body state.
    OBS_DIM = 25

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        radius: float = 1.5,
        alt: float = 1.0,
        lap_s: float = 8.0,
        cable_length: float = 1.0,
        dt: float = 0.01,
        alive: float = 0.5,
        contour_far_weight: float = 3.0,
        contour_near_weight: float = 6.0,
        precision_weight: float = 4.0,
        precision_scale: float = 0.05,
        lag_weight: float = 2.0,
        swing_weight: float = 0.5,
        spin_weight: float = 0.005,
    ):
        """Configure the payload's ring, the rig geometry, and the reward weights.

        Args:
            num_envs: env batch size.
            device: tensor device.
            radius: ring radius [m] (matches `slung_track`'s classical baseline).
            alt: ring altitude [m] -- the PAYLOAD's height; the drone flies ~L above.
            lap_s: seconds per lap (reference rate omega = 2*pi / lap_s).
            cable_length: hook-to-payload length [m]; MUST match the composed
                `PayloadCfg.cable_length` (spawn height + cable-direction obs scale).
            dt: env physics step [s]; MUST match `LabVectorizedEnvCfg.sim.dt`.
            alive: per-step survival bonus (the anti-suicide term; see `HoverTask`).
            contour_far_weight: linear far-pull onto the ring (dominant, with near).
            contour_near_weight: exponential precision term near the ring.
            precision_weight: a third, SHARPEST contour tier paying only in the last
                few cm -- measured: the 0.2 m tier alone plateaus PPO near ~10 cm
                payload RMS; this tier carries the gradient below it.
            precision_scale: the sharp tier's exponential length scale [m].
            lag_weight: softer along-path term (ride the reference clock).
            swing_weight: penalty on cable tilt from vertical, `1 - cable_z` -- mild,
                so it damps flailing without fighting the ~5 deg tilt the centripetal
                acceleration genuinely needs.
            spin_weight: body angular-speed penalty (yaw is otherwise a free DOF).
        """
        self._n = num_envs
        self._dev = device
        self._R = radius
        self._h = alt
        self._omega = 2.0 * math.pi / lap_s
        self._len = cable_length
        self._dt = dt
        self._alive = alive
        self._w_far = contour_far_weight
        self._w_near = contour_near_weight
        self._w_prec = precision_weight
        self._s_prec = precision_scale
        self._w_lag = lag_weight
        self._w_swing = swing_weight
        self._w_spin = spin_weight
        self._phase = torch.zeros(num_envs, device=device)  # per-env ring angle [rad]
        z = torch.zeros(num_envs, device=device)  # metric caches, filled in post_step
        self._m_err, self._m_contour = z, z.clone()
        self._m_lag, self._m_swing = z.clone(), z.clone()

    # ----------------------------------------------------------- ring geometry
    def _payload(self, state: State) -> tuple[torch.Tensor, torch.Tensor]:
        """The payload position/velocity -- loud if the rig was not composed."""
        if state.payload_position is None or state.payload_velocity is None:
            raise ValueError(
                "PayloadTrackTask needs the slung rig: set LabVectorizedEnvCfg.payload"
                " (env.payload=true / task=payload_track in the examples RunCfg)"
            )
        return state.payload_position, state.payload_velocity

    def _ref(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference payload position + velocity on the ring at each env's phase."""
        c, s = torch.cos(self._phase), torch.sin(self._phase)
        pos = torch.stack([self._R * c, self._R * s, torch.full_like(c, self._h)], -1)
        w = self._omega
        vel = torch.stack([-self._R * w * s, self._R * w * c, torch.zeros_like(c)], -1)
        return pos, vel

    def _errors(self, payload_pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """MPCC path errors of the PAYLOAD: contouring (off-ring) and arc lag."""
        e_radial = torch.linalg.norm(payload_pos[..., :2], dim=-1) - self._R
        e_alt = payload_pos[..., 2] - self._h
        e_contour = torch.sqrt(e_radial**2 + e_alt**2 + 1e-12)
        d = self._phase - torch.atan2(payload_pos[..., 1], payload_pos[..., 0])
        e_lag = self._R * _wrap_to_pi(d)  # signed arc behind the clock [m]
        return e_contour, e_lag

    def _swing(self, state: State, payload_pos: torch.Tensor) -> torch.Tensor:
        """Cable tilt from vertical as `1 - cable_z` (0 at the hang, 1 horizontal)."""
        cable = state.position - payload_pos
        cable_z = cable[..., 2] / cable.norm(dim=-1).clamp_min(1e-6)
        return 1.0 - cable_z.clamp(-1.0, 1.0)

    # ------------------------------------------------------------- Task contract
    def observation(self, state: State) -> torch.Tensor:
        """Payload track error + feed-forward + swing state + drone rigid-body state.

        Wind is NOT observed -- robustness must come from the payload's response.
        """
        p, v = self._payload(state)
        ref_pos, ref_vel = self._ref()
        ref_acc = -(self._omega**2) * ref_pos.clone()
        ref_acc[..., 2] = 0.0  # centripetal: toward the ring axis, level
        cable = (state.position - p) / self._len  # ~unit: the swing state
        return torch.cat(
            [
                ref_pos - p,
                ref_vel,
                ref_acc,
                v,
                cable,
                state.linear_velocity,
                state.attitude,
                state.angular_velocity,
            ],
            dim=-1,
        )

    def reward(self, state: State) -> torch.Tensor:
        """Positive-dominant MPCC reward on the PAYLOAD + swing/spin regularizers.

        The `PerceptionTrackTask` shape, plus one tier: contouring dominates with
        THREE scales -- a linear far-pull onto the ring, an exponential near term
        (no dead zone to stall in), and a sharp precision term that only pays in
        the last few cm -- and lag stays a softer tanh so the ring wins. The swing
        term is mild by design: the centripetal acceleration genuinely tilts the
        cable ~5 deg, and a heavy swing penalty would fight the maneuver itself.
        """
        p, _v = self._payload(state)
        e_contour, e_lag = self._errors(p)
        c_far = (1.0 - e_contour / 1.5).clamp(min=0.0)
        c_near = torch.exp(-e_contour / 0.2)
        c_prec = torch.exp(-e_contour / self._s_prec)
        lag = 1.0 - torch.tanh(e_lag.abs())
        spin = torch.linalg.norm(state.angular_velocity, dim=-1)
        return (
            self._alive
            + self._w_far * c_far
            + self._w_near * c_near
            + self._w_prec * c_prec
            + self._w_lag * lag
            - self._w_swing * self._swing(state, p)
            - self._w_spin * spin
        )

    def done(self, state: State) -> torch.Tensor:
        """Terminate on drone/payload ground contact or payload divergence (> 5 m)."""
        p, _v = self._payload(state)
        grounded = state.position[..., 2] < 0.15
        payload_floor = p[..., 2] < 0.05
        ref_pos, _ = self._ref()
        diverged = (ref_pos - p).norm(dim=-1) > 5.0
        return grounded | payload_floor | diverged

    def post_step(self, state: State) -> None:
        """Advance every env's phase once per step; cache the payload metrics."""
        self._phase += self._omega * self._dt
        p, _v = self._payload(state)
        e_contour, e_lag = self._errors(p)
        ref_pos, _ = self._ref()
        self._m_err = (ref_pos - p).norm(dim=-1)
        self._m_contour, self._m_lag = e_contour, e_lag.abs()
        swing = (1.0 - self._swing(state, p)).clamp(-1.0, 1.0)
        self._m_swing = torch.rad2deg(torch.arccos(swing))

    def metrics(self) -> dict[str, torch.Tensor]:
        """Per-env diagnostics in env `extras` -- the `slung_track` metric names."""
        return {
            "payload_err": self._m_err,  # |ref - payload| (the table's RMS source)
            "contour_err": self._m_contour,  # off the ring
            "lag_err": self._m_lag,  # along-path arc behind the clock
            "swing_deg": self._m_swing,  # cable tilt from vertical
        }

    def reset(self, env_ids: Any = None) -> None:
        """Re-draw a uniform ring phase for the resetting envs."""
        idx = slice(None) if env_ids is None else env_ids
        n = self._phase[idx].shape[0]
        self._phase[idx] = torch.rand(n, device=self._dev) * (2.0 * math.pi)

    def initial_state(self, env_ids: Any) -> dict[str, torch.Tensor]:
        """Spawn the drone L above the payload's ring point, co-moving with the clock.

        The runner zeroes the cable joints at reset, so the payload hangs exactly
        `cable_length` below the drone -- placing the drone at `ref + L*z_hat` puts
        the PAYLOAD on the ring (up to the small spawn box), moving with it.
        """
        phase = self._phase[env_ids]
        c, s = torch.cos(phase), torch.sin(phase)
        n = phase.shape[0]
        pos = torch.stack(
            [self._R * c, self._R * s, torch.full_like(c, self._h + self._len)], -1
        )
        pos += 0.1 * (2.0 * torch.rand_like(pos) - 1.0)  # small spawn box
        att = torch.zeros(n, 4, device=self._dev)
        att[:, 3] = 1.0  # identity xyzw: level, yaw 0 (yaw is a free DOF; spin-penal.)
        w = self._omega
        tang = torch.stack([-self._R * w * s, self._R * w * c, torch.zeros_like(c)], -1)
        return {
            "position": pos,
            "attitude": att,
            "linear_velocity": tang,
            "angular_velocity": torch.zeros((n, 3), device=self._dev),
        }
