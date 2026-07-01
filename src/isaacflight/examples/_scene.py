"""IDR-style scene dressing for the examples: ground + cool dome + tilted key light.

Imports isaaclab, so use it only AFTER the SimulationApp boots (like the examples that
call it). Mirrors isaac-drone-racing's lighting -- a soft, cool DomeLight for ambient
fill plus a tilted DistantLight key, so the drone/scene reads with 3D depth instead of
washing out flat under a dome alone.
"""

from __future__ import annotations

import isaaclab.sim as sim_utils
from isaaclab.utils.math import quat_from_euler_xyz
import torch


def add_ground_and_lighting(prefix: str = "/World") -> None:
    """Ground plane + cool ambient DomeLight + a tilted DistantLight key."""
    # color=None keeps the default_environment.usd native blue grid (IDR look);
    # the GroundPlaneCfg default color (0,0,0) would override it to gray.
    ground = sim_utils.GroundPlaneCfg(color=None)
    ground.func(f"{prefix}/ground", ground)
    dome = sim_utils.DomeLightCfg(intensity=1000.0, color=(0.80, 0.85, 0.92))
    dome.func(f"{prefix}/DomeLight", dome)
    # Directional key for 3D shading (IDR tilts its key by RotateXYZ(-55,0,35) deg).
    q = quat_from_euler_xyz(
        torch.tensor([-0.96]), torch.tensor([0.0]), torch.tensor([0.61])
    )
    key = sim_utils.DistantLightCfg(intensity=3000.0)
    key.func(f"{prefix}/KeyLight", key, orientation=tuple(q[0].tolist()))
