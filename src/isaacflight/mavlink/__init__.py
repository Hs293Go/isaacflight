"""isaacflight.mavlink -- the PX4 SITL / autopilot-in-the-loop path (opt-in, pymavlink).

Not imported by the kernel `isaacflight` package: it needs the `sitl` dependency group
(`uv sync --group sitl`), so the kernel still imports torch-only without pymavlink. PX4
only (no ArduPilot). The HIL wire codec (`hil`) is pure pymavlink -- no isaaclab, no
torch -- so it unit-tests against a loopback with neither Isaac nor PX4 booted.
"""
