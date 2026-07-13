"""isaacflight — GPU-parallel, Isaac Lab-native flight + aerial-manipulation framework.

The reusable KERNEL distilled from two lineages (see README):
  - Pegasus Simulator — the Vehicle / Sensor / Backend composition shape (+ SITL).
  - isaac-drone-racing (IDR) — GPU-parallel DirectRLEnv, the modern tensor API, the
    torch frame conversions, and batch-native everything.

The kernel is torch-native: it imports without booting the sim (torch alone, no
`isaaclab` at module load — Isaac types only under TYPE_CHECKING), so the contracts stay
testable; the concrete Isaac Lab layer (Articulation vehicle, vectorized runner)
implements them. The eight kernel concepts: sim lifecycle, State + frame conversions,
Vehicle=Articulation, Sensor, Backend, Actuation, Task, Runner — all batched.
"""

from isaacflight import conversions, so3
from isaacflight.actuation import Actuation
from isaacflight.backends import Backend
from isaacflight.control import PDController
from isaacflight.eskf import Eskf, EskfConfig
from isaacflight.motor import InstantMotor, LaggedMotor, Motor, MotorDRConfig
from isaacflight.payload import PayloadCfg
from isaacflight.quadrotor import BodyDrag, Quadrotor
from isaacflight.runners import LockstepRunner, Runner, VectorizedRunner
from isaacflight.sensors import (
    Barometer,
    BarometerMeasurement,
    BarometerNoiseConfig,
    Imu,
    ImuMeasurement,
    ImuNoiseConfig,
    LocalPosition,
    LocalPositionMeasurement,
    LocalPositionNoiseConfig,
    Magnetometer,
    MagnetometerMeasurement,
    MagnetometerNoiseConfig,
    Sensor,
)
from isaacflight.state import State
from isaacflight.task import Task, TaskFactory
from isaacflight.tasks import HoverTask, PayloadTrackTask, RaceTask
from isaacflight.vehicle import Vehicle
from isaacflight.wind import WindCfg, WindField, quadratic_drag

__all__ = [
    "Actuation",
    "Backend",
    "Barometer",
    "BarometerMeasurement",
    "BarometerNoiseConfig",
    "BodyDrag",
    "Eskf",
    "EskfConfig",
    "HoverTask",
    "Imu",
    "ImuMeasurement",
    "ImuNoiseConfig",
    "InstantMotor",
    "LaggedMotor",
    "LocalPosition",
    "LocalPositionMeasurement",
    "LocalPositionNoiseConfig",
    "LockstepRunner",
    "Magnetometer",
    "MagnetometerMeasurement",
    "MagnetometerNoiseConfig",
    "Motor",
    "MotorDRConfig",
    "PDController",
    "PayloadCfg",
    "PayloadTrackTask",
    "Quadrotor",
    "RaceTask",
    "Runner",
    "Sensor",
    "State",
    "Task",
    "TaskFactory",
    "VectorizedRunner",
    "Vehicle",
    "WindCfg",
    "WindField",
    "conversions",
    "quadratic_drag",
    "so3",
]
