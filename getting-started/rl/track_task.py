"""Perception-aware tracking of a DRIFTING target — an RL take on the PAMPC problem.

The base problem is PAMPC's (Falanga et al., IROS 2018; github.com/uzh-rpg/rpg_mpc): fly
an action objective while a body-fixed camera keeps a landmark in view — here, orbit a
target on a circle keeping a forward camera on it. We go one past the *static* landmark:
the target drifts at a **constant velocity**, so the orbit translates and the drone
must chase AND orbit AND keep the camera locked — an MPC re-solves a nonlinear program
every step with the target's predicted trajectory; the policy is a fixed forward pass.

Tracking uses MPCC's decomposition (Model Predictive Contouring Control), now measured
relative to the MOVING target center:
  * contouring  e_c = hypot(|p_xy - t_xy| - R, p_z - h)  -- off the ring; static, cheap
  * lag         e_l = R * wrap(phase - atan2(p-t))       -- along-path; speed-limited
Contouring dominates (linear far-pull + an exponential precision term); lag is softer.
The reference feedforward (velocity + centripetal accel) carries the drift, so the net
sees where the moving orbit is heading. Perception: yaw so the body +x axis stays on the
target. A CURRICULUM ramps drift 0 -> `drift_speed` over `warmup_steps`, so a policy
warm-started on the static case (drift 0) meets ever-faster targets as it trains.

Downstream-consumer code: public API only (`from isaacflight import State, Task, so3`),
hosted by `LabVectorizedEnv` via `cfg.task_factory` -- the kernel never names this task.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from isaacflight import State, Task, so3  # the public contract + rotation foundation

_RADIUS = 2.0  # orbit radius [m]
_ALT = 1.5  # orbit / target altitude [m]
_LAP_S = 6.0  # seconds per lap -> reference angular rate omega = 2*pi / lap
_FOV_HALF = math.radians(30.0)  # camera half-FOV [rad] (60 deg total cone)
_DT = 0.01  # MUST match LabVectorizedEnvCfg.sim.dt (100 Hz) -- advances ref + drift
_DRIFT = 0.5  # max target drift speed [m/s] (curriculum ramps up to this)
_WARMUP = 5000  # policy-steps to ramp drift 0 -> full (curriculum length)


class PerceptionTrackTask(Task):
    """Orbit a constant-velocity DRIFTING target while keeping a camera locked on it.

    The reference orbits the target's MOVING centre (`radius`/`alt`, period `lap_s`).
    The policy holds the ring (contouring), rides the reference round it (lag), and
    yaws the body +x camera onto the target (perception). Each env carries its own
    phase and a constant per-episode drift velocity, capped by a curriculum that ramps
    0 -> `drift_speed` over `warmup_steps` (set `eval_mode` to skip the ramp and pin the
    drift at `drift_speed`). Spawns land ON the ring, co-moving with orbit + drift.
    """

    # rel_ref(3)+ref_vel(3)+ref_acc(3)+lin_vel(3)+attitude(4)+ang_vel(3)+target_body(3).
    # Drift rides in ref_vel + the moving rel_ref/target_body -- so the obs LAYOUT is
    # identical to the static task and a static-trained checkpoint warm-starts cleanly.
    OBS_DIM = 22

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        radius: float = _RADIUS,
        alt: float = _ALT,
        lap_s: float = _LAP_S,
        drift_speed: float = _DRIFT,
        warmup_steps: int = _WARMUP,
        eval_mode: bool = False,
    ):
        """Store orbit + drift-curriculum config; init phase, target state, caches."""
        self._n = num_envs
        self._dev = device
        self._R = radius
        self._h = alt
        self._omega = 2.0 * math.pi / lap_s
        self._drift = drift_speed
        self._warmup = warmup_steps
        self._eval = eval_mode
        self._ex = torch.tensor([1.0, 0.0, 0.0], device=device)  # camera axis (body +x)
        self._phase = torch.zeros(num_envs, device=device)  # per-env orbit angle [rad]
        self._tpos = torch.zeros(num_envs, 3, device=device)  # target position (moves)
        self._tpos[:, 2] = alt
        self._tvel = torch.zeros(num_envs, 3, device=device)  # constant drift velocity
        self._nstep = 0  # policy-steps seen (drives the curriculum ramp)
        z = torch.zeros(num_envs, device=device)  # metric caches, filled in post_step
        self._m_track, self._m_bearing, self._m_fov = z, z.clone(), z.clone()
        self._m_contour, self._m_lag = z.clone(), z.clone()

    # ----------------------------------------------------------- orbit geometry
    def _ref(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Reference pos + vel: the orbit point about the MOVING target centre."""
        c, s = torch.cos(self._phase), torch.sin(self._phase)
        off = torch.stack([self._R * c, self._R * s, torch.zeros_like(c)], -1)
        w = self._omega
        tang = torch.stack([-self._R * w * s, self._R * w * c, torch.zeros_like(c)], -1)
        return self._tpos + off, self._tvel + tang  # add the target drift to both

    def _bearing(self, state: State) -> torch.Tensor:
        """Angle [rad] between the body-+x camera axis and the drone->target ray."""
        cam = so3.quat_rotate(state.attitude, self._ex.expand_as(state.position))
        ray = self._tpos - state.position
        ray = ray / ray.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.arccos((cam * ray).sum(dim=-1).clamp(-1.0, 1.0))

    def _errors(self, state: State) -> tuple[torch.Tensor, torch.Tensor]:
        """MPCC path errors about the moving target: contouring and along-path lag."""
        rel = state.position - self._tpos  # drone relative to the target centre
        e_radial = torch.linalg.norm(rel[..., :2], dim=-1) - self._R  # off the ring
        e_alt = rel[..., 2]  # p_z - h  (target z is h)
        e_contour = torch.sqrt(e_radial**2 + e_alt**2 + 1e-12)  # perpendicular-to-path
        d = self._phase - torch.atan2(rel[..., 1], rel[..., 0])  # clock - drone phase
        e_lag = self._R * torch.atan2(torch.sin(d), torch.cos(d))  # signed arc lag [m]
        return e_contour, e_lag

    # ------------------------------------------------------------- Task contract
    def observation(self, state: State) -> torch.Tensor:
        """Track error + feedforward (carries drift) + own state + target dir."""
        ref_pos, ref_vel = self._ref()
        rel_ref = ref_pos - state.position
        ref_acc = -(self._omega**2) * (ref_pos - self._tpos)  # centripetal (xy; z=0)
        ray = self._tpos - state.position
        tgt_body = so3.quat_rotate(so3.quat_conjugate(state.attitude), ray)
        tgt_body = tgt_body / tgt_body.norm(dim=-1, keepdim=True).clamp_min(1e-6)
        return torch.cat(
            [
                rel_ref,
                ref_vel,
                ref_acc,
                state.linear_velocity,
                state.attitude,
                state.angular_velocity,
                tgt_body,
            ],
            dim=-1,
        )

    def reward(self, state: State) -> torch.Tensor:
        """Positive-dominant, MPCC-decomposed: alive + contouring + lag + perception.

        CONTOURING (off-ring) is DOMINANT (weights 3 + 6), two-scale: a steep linear
        ramp (`1 - e_c/1.5`) pulls onto the ring, then an EXPONENTIAL precision term
        (`exp(-e_c/0.2)`) escalating toward 0 -- exponential, not Gaussian, so there
        is no dead zone to stall in. LAG (along-path) is a softer `tanh` at low weight
        so the ring wins; the reference feedforward carries the drift so the policy
        can anticipate the translating orbit. Perception stays a sharp `tanh`. Same
        shape as the static task -- only the errors are about the MOVING target.
        """
        e_contour, e_lag = self._errors(state)
        bearing = self._bearing(state)
        spin = state.angular_velocity.norm(dim=-1)
        c_far = (1.0 - e_contour / 1.5).clamp(min=0.0)  # steep pull onto the ring
        c_near = torch.exp(-e_contour / 0.2)  # exponential: gradient all the way to 0
        lag = 1.0 - torch.tanh(e_lag.abs() / 1.0)  # softer -> keep up with the clock
        perc = 1.0 - torch.tanh(bearing / 0.5)  # (0, 1], sharp when camera on target
        return 0.5 + 3.0 * c_far + 6.0 * c_near + 2.0 * lag + 1.5 * perc - 0.005 * spin

    def done(self, state: State) -> torch.Tensor:
        """Terminate on ground contact (z < 0.15 m) or divergence (> 5 m off ref)."""
        grounded = state.position[..., 2] < 0.15
        ref_pos, _ = self._ref()
        diverged = (ref_pos - state.position).norm(dim=-1) > 5.0
        return grounded | diverged

    def post_step(self, state: State) -> None:
        """Drift the target + advance every phase once per step; cache the metrics."""
        self._nstep += 1
        self._tpos = self._tpos + self._tvel * _DT  # constant-velocity drift
        self._phase = self._phase + self._omega * _DT
        e_contour, e_lag = self._errors(state)
        ref_pos, _ = self._ref()
        self._m_track = (ref_pos - state.position).norm(dim=-1)  # combined |ref - pos|
        self._m_contour, self._m_lag = e_contour, e_lag.abs()
        self._m_bearing = self._bearing(state)
        self._m_fov = (self._m_bearing < _FOV_HALF).float()  # 1 = target in the FOV

    def metrics(self) -> dict[str, torch.Tensor]:
        """Per-env diagnostics surfaced in env `extras` for the eval (play_track.py)."""
        return {
            "track_err": self._m_track,  # combined |ref - pos| (continuity)
            "contour_err": self._m_contour,  # MPCC contouring: distance off the ring
            "lag_err": self._m_lag,  # MPCC lag: along-path arc behind the clock
            "bearing_deg": torch.rad2deg(self._m_bearing),
            "fov_in": self._m_fov,
        }

    def _drift_frac(self) -> float:
        """Curriculum ramp: 0 -> 1 over `warmup_steps` (1 immediately in eval)."""
        if self._eval or self._warmup <= 0:
            return 1.0
        return min(1.0, self._nstep / self._warmup)

    def reset(self, env_ids: Any = None) -> None:
        """Reset phase, re-centre the target, sample a capped drift velocity."""
        idx = slice(None) if env_ids is None else env_ids
        n = self._phase[idx].shape[0]
        self._phase[idx] = torch.rand(n, device=self._dev) * (2.0 * math.pi)
        self._tpos[idx] = 0.0  # target starts at the env origin ...
        self._tpos[idx, 2] = self._h  # ... at orbit altitude
        # constant drift: random heading, speed capped by the curriculum (fixed in eval)
        ang = torch.rand(n, device=self._dev) * (2.0 * math.pi)
        spd = self._drift * (
            torch.full((n,), 1.0, device=self._dev)
            if self._eval
            else self._drift_frac() * torch.rand(n, device=self._dev)
        )
        self._tvel[idx] = 0.0
        self._tvel[idx, 0] = spd * torch.cos(ang)
        self._tvel[idx, 1] = spd * torch.sin(ang)

    def initial_state(self, env_ids: Any) -> dict[str, torch.Tensor]:
        """Spawn ON the ring about the target's start, co-moving with orbit + drift."""
        phase = self._phase[env_ids]
        c, s = torch.cos(phase), torch.sin(phase)
        n = phase.shape[0]
        pos = torch.stack([self._R * c, self._R * s, torch.full_like(c, self._h)], -1)
        pos += 0.1 * (2.0 * torch.rand_like(pos) - 1.0)  # small spawn box
        yaw = phase + math.pi  # nose toward the centre -> camera on the target
        qz, qw = torch.sin(yaw / 2.0), torch.cos(yaw / 2.0)
        zero = torch.zeros_like(qz)
        att = torch.stack([zero, zero, qz, qw], dim=-1)  # xyzw: level, yaw only
        w = self._omega
        tang = torch.stack([-self._R * w * s, self._R * w * c, torch.zeros_like(c)], -1)
        return {
            "position": pos,
            "attitude": att,
            "linear_velocity": tang + self._tvel[env_ids],  # orbit + target drift
            "angular_velocity": torch.zeros((n, 3), device=self._dev),
        }
