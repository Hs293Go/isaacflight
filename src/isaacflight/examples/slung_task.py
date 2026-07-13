"""PayloadTrackTask: THE SLUNG PAYLOAD tracks a ring, beside its slung examples.

The RL member of the slung family (`slung_track` classical baseline, `slung_eval`
head-to-head, `viz_slung`) -- moved out of the kernel with the other reference tasks;
the kernel never names tasks. Torch-only (no isaaclab): imports and unit-tests
without a sim boot.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from isaacflight.state import State
from isaacflight.task import Task


def _wrap_to_pi(a: torch.Tensor) -> torch.Tensor:
    """Wrap angles to (-pi, pi] (the arc-lag helper; mirrors race_task's)."""
    return torch.atan2(torch.sin(a), torch.cos(a))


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
            alive: per-step survival bonus (the anti-suicide, positive-dominant term).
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
