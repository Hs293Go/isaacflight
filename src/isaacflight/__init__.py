"""isaacflight — GPU-parallel, Isaac Lab-native flight + aerial-manipulation framework.

The reusable KERNEL distilled from three lineages (see README):
  - Pegasus Simulator — the Vehicle / Sensor / Backend composition shape.
  - quadsim — the headless, pip-packaged cleanup of Pegasus.
  - isaac-drone-racing (IDR) — GPU-parallel DirectRLEnv, the modern tensor API, the
    torch frame conversions, and batch-native everything.

The kernel is torch-native: it imports without booting the sim (torch alone, no
`isaaclab` at module load — Isaac types only under TYPE_CHECKING), so the contracts stay
testable; the concrete Isaac Lab layer (Articulation vehicle, vectorized runner)
implements them. The eight kernel concepts: sim lifecycle, State + frame conversions,
Vehicle=Articulation, Sensor, Backend, Actuation, Task, Runner — all batched.
"""

from isaacflight import conversions
from isaacflight.actuation import Actuation
from isaacflight.backends import Backend
from isaacflight.plant import QuadrotorPlant
from isaacflight.runners import LockstepRunner, Runner, VectorizedRunner
from isaacflight.sensors import Sensor
from isaacflight.state import State
from isaacflight.task import Task
from isaacflight.tasks import HoverTask
from isaacflight.vehicle import Vehicle

__all__ = [
    "Actuation",
    "Backend",
    "HoverTask",
    "LockstepRunner",
    "QuadrotorPlant",
    "Runner",
    "Sensor",
    "State",
    "Task",
    "VectorizedRunner",
    "Vehicle",
    "conversions",
]
