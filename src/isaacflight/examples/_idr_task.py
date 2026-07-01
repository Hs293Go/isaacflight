"""IDRRaceTask: emit IDR's exact 20-d build_obs so an IDR policy transfers into IF.

Sim2sim path (b): reuse IDR's `RaceCourseTorch` (figure8 gates, the NED gate-frame
`build_obs`, the gate rules) INSIDE IF's runner, while IF keeps its own `Quadrotor`
dynamics. IF's ENU-FLU `State` becomes IDR's 16-d NED world_state via the State's
own NED accessors (motor_w ~ the last command -- IF has no motor lag), then
`course.build_obs` -> the 20-d obs IDR's `race_classical` policy was trained on. If that
policy flies here, transfer holds despite the dynamics gap; else that failure motivates
the faithful `EffectivenessQuadrotor` (path a).

Imports the IDR sibling (Isaac-free: course/config/conversions), so it adds IDR's
src to sys.path. A transfer-experiment module -- lazily imported by the runner only for
`task=idr`, never by the kernel.
"""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

import torch

from isaacflight import conversions
from isaacflight.state import State
from isaacflight.task import Task

_IDR_SRC = Path(__file__).resolve().parents[4] / "isaac-drone-racing/src"
if str(_IDR_SRC) not in sys.path:
    sys.path.insert(0, str(_IDR_SRC))
_FIGURE8 = (
    Path(__file__).resolve().parents[4]
    / "isaac-drone-racing/examples/conf/track/figure8.yaml"
)

from isaacrace.config import RaceTrackConfig, RandomSpawnConfig  # noqa: E402
from isaacracelab.course_torch import RaceCourseTorch  # noqa: E402


class IDRRaceTask(Task):
    """Hosts IDR's RaceCourseTorch in IF: 20-d NED build_obs + IDR's gate rules."""

    OBS_DIM = 20

    def __init__(
        self,
        num_envs: int,
        device: torch.device | str,
        rate_penalty: float | None = None,
    ):
        """Build IDR's figure8 course on `device` and the per-env race state."""
        from omegaconf import OmegaConf

        d = OmegaConf.to_container(OmegaConf.load(_FIGURE8), resolve=True)
        track = RaceTrackConfig.from_dict(d)
        self._course = RaceCourseTorch(
            track, device=device, spawn_cfg=RandomSpawnConfig()
        )
        self._num_gates = self._course.num_gates
        n, dev = num_envs, device
        z = torch.zeros(n, device=dev)
        self._target_gate = z.long()
        self._gates_passed = z.long()
        self._motor_w = torch.zeros((n, 4), device=dev)
        self._pos_old = torch.zeros((n, 3), device=dev)
        self._progress = z.clone()
        self._passed = z.bool()
        self._crashed = z.bool()
        self._rate_penalty = (
            self._course.RATE_PENALTY if rate_penalty is None else float(rate_penalty)
        )

    def set_command(self, action: torch.Tensor) -> None:
        """Runner hook: IF has no motor lag; approximate motor_w by the last command."""
        self._motor_w = action

    def set_motor_state(self, motor_w: torch.Tensor) -> None:
        """Runner hook (effectiveness plant): the REAL lagged motor_w for the obs."""
        self._motor_w = motor_w

    def observation(self, state: State) -> torch.Tensor:
        """IF ENU-FLU State -> IDR 16-d NED world_state -> the 20-d gate-frame obs."""
        ned = torch.cat(
            [
                state.position_ned(),
                state.linear_velocity_ned(),
                state.euler_ned_frd(),
                state.angular_velocity_frd(),
                self._motor_w,
            ],
            dim=-1,
        )
        return self._course.build_obs(ned, self._target_gate)

    def pre_step(self, state: State) -> None:
        """Latch the pre-physics ENU position for the progress reward."""
        self._pos_old = state.position.clone()

    def post_step(self, state: State) -> None:
        """Score progress / gate pass (IDR rules, ENU), advance target, flag crashes."""
        pos_new = state.position
        tg = self._target_gate
        self._progress = self._course.progress(self._pos_old, pos_new, tg)
        passed, collided = self._course.gate_passed(self._pos_old, pos_new, tg)
        self._passed = passed
        self._gates_passed += passed.long()
        self._target_gate = self._course.advance_gate(tg, passed)
        self._crashed = self._course.out_of_bounds(pos_new) | collided

    def reward(self, state: State) -> torch.Tensor:
        """Progress + gate bonus - rate penalty; crash -> CRASH_REWARD."""
        spin = torch.linalg.norm(state.angular_velocity, dim=-1)
        base = self._progress + 10.0 * self._passed.float() - self._rate_penalty * spin
        crash = base.new_tensor(self._course.CRASH_REWARD)
        return torch.where(self._crashed, crash, base)

    def done(self, state: State) -> torch.Tensor:
        """Crashed: ground / OOB / off-window gate collision (IDR semantics)."""
        _ = state
        return self._crashed

    def metrics(self) -> dict[str, torch.Tensor]:
        """Per-env gates passed this episode."""
        return {"gates_passed": self._gates_passed.float()}

    def initial_state(self, env_ids: Any) -> dict[str, torch.Tensor]:
        """IDR's sample_spawn (behind a random gate, NED) -> env-local ENU-FLU spawn."""
        n = int(env_ids.shape[0]) if torch.is_tensor(env_ids) else len(env_ids)
        g, ned = self._course.sample_spawn(n, randomize=True)
        self._target_gate[env_ids] = g
        self._motor_w[env_ids] = ned[:, 12:16]
        euler_q = conversions.euler_xyz_to_quat_xyzw(ned[:, 6:9])
        att = conversions.quat_aero_isaac(euler_q)
        rates = conversions.quat_rotate_xyzw(att, conversions.vec_flu_frd(ned[:, 9:12]))
        return {
            "position": conversions.vec_enu_ned(ned[:, 0:3]),  # NED -> ENU
            "attitude": att,  # xyzw, FLU->ENU
            "linear_velocity": conversions.vec_enu_ned(ned[:, 3:6]),
            "angular_velocity": rates,  # world frame
        }

    def reset(self, env_ids: Any = None) -> None:
        """Reset per-episode race state for `env_ids`."""
        idx = slice(None) if env_ids is None else env_ids
        self._target_gate[idx] = 0
        self._gates_passed[idx] = 0
        self._motor_w[idx] = 0.0
        self._progress[idx] = 0.0
        self._passed[idx] = False
        self._crashed[idx] = False
