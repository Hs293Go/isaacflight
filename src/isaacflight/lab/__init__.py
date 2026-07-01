"""isaacflight.lab — concrete Isaac Lab implementations of the kernel contracts.

Home of the opt-in `isaaclab` dependency group: the `Articulation` `Vehicle` and the
`DirectRLEnv` `VectorizedRunner`. Modules that import `isaaclab` require a booted
SimulationApp/AppLauncher BEFORE import (like IDR's entry points), so this
`__init__` stays import-light — import the concrete classes explicitly, post-boot. The
kernel (`isaacflight`) itself stays Isaac-free.
"""
