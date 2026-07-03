# isaacflight — getting started: PX4 SITL

An **out-of-tree** project that puts a real **PX4 autopilot** in the loop with an Isaac Sim
drone, through isaacflight's **public API only** (no `examples._sitl` private rig). PX4 runs
its true firmware — EKF2, the position/attitude controllers, the mixer — and Isaac is the
plant it closes its loop around over MAVLink **HIL**. This is the sim2real validation seam:
the same autopilot flies SITL here and real hardware unchanged.

```
getting-started/sitl/
├── pyproject.toml   # consumer: isaacflight path dep + isaaclab + sitl groups + nvidia index
├── .python-version  # 3.11 (Isaac Sim 5.1 / Isaac Lab 2.3.x is cp311)
├── fly_hover.py     # boot Isaac → assemble the HIL rig → launch PX4 → arm + AUTO.TAKEOFF
└── README.md        # this file
```

## Prerequisites

1. **A built PX4-Autopilot.** Clone and build the SITL target once:
   ```bash
   git clone https://github.com/PX4/PX4-Autopilot --recursive
   cd PX4-Autopilot && make px4_sitl_default
   ```
   The demo launches `build/px4_sitl_default/bin/px4` with model `none_iris`; pass `--px4_dir`
   if it isn't at the default location.
2. **Two free MAVLink ports:** `4560` (HIL — PX4 dials into Isaac) and `14540` (GCS command).

## 1. Sync both dependency groups

isaacflight is consumed as an editable path dep (see `pyproject.toml`); the heavy stacks are
opt-in groups mirroring isaacflight's own — the Isaac Lab plant **and** the pymavlink HIL path:

```bash
# from getting-started/sitl/ ; env -u PYTHONPATH keeps a sourced ROS PYTHONPATH from leaking in
env -u PYTHONPATH uv sync --group isaaclab --group sitl
```

## 2. Fly it

```bash
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
    python -u fly_hover.py --headless
```

PX4 boots, EKF2 settles, the demo arms and issues `NAV_TAKEOFF` to `--alt` (2.5 m). The
verdict — mirrored to `/tmp/isaacflight_gs_sitl.txt` — checks the **true** Isaac position
climbs past 0.6 m. Drop `--headless` to watch it in the viewport. First boot compiles shaders
(slow); PX4's log goes to `/tmp/px4_gs_sitl.log`.

## The public surface this demo relies on

- `from isaacflight import Imu, LocalPosition, ImuNoiseConfig, LocalPositionNoiseConfig` — sensors.
- `from isaacflight.airframe import load_airframe, build_quadrotor` — the data-driven airframe.
- `from isaacflight.lab.vehicle import ArticulationVehicle` — the Vehicle over an Articulation.
- `from isaacflight.mavlink ...` — the PX4/HIL stack: `Px4Backend`, `LockstepSession`, `HilCodec`,
  `GeodeticHome`, `Px4LockstepRunner`, `Px4CommandLink`, `px4_commands`, `Px4Process`,
  `MavutilTransport`.

## What this demo reveals

The [RL track](../rl/) reuses **one** public class — `LabVectorizedEnv` — that encapsulates the
whole env. The SITL stack has **no equivalent one-call rig**: `fly_hover.py` assembles the iris
HIL rig from the public pieces by hand (spawn the USD, add a ground collider, wire sensors +
backend + runner). That is the honest state today, and a good candidate for a future
`isaacflight.sitl` helper to encapsulate — exactly the kind of gap a public-API-only consumer is
meant to surface. The in-tree `scripts/sitl_hover.py` is the maintained full-stack flight (it
adds cosmetic prop-spin + body drag on this minimal rig) and doubles as the `sitl`-tier
integration test; this is the minimal public-API intro.
