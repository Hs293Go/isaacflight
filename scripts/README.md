# `scripts/` — developer & CI tooling

Runnables for **developers and CI**, *not* shipped as product. Nothing here is part of the
installed `isaacflight` package — it lives outside `src/`.

This repo has four kinds of runnable, and the distinction is deliberate:

| Kind | Home | Run it via |
|---|---|---|
| **Prod user command** | `[project.scripts]` → `isaacflight.apps` | `uv run isaacflight-<cmd>` |
| **Pedagogical demo** (scripted verdict) | `src/isaacflight/examples/` | `python -m isaacflight.examples.<x>` |
| **Dev / CI check, build, driver** | **`scripts/`** (here) | `python scripts/<x>.py` |
| **Out-of-tree consumer** | `getting-started/` | its own uv project |

## What's here

- **Exit-honest smokes** — `smoke_vehicle.py`, `smoke_runner.py`, `sitl_hover.py`,
  `sitl_smoke.py`. Each boots Isaac / PX4 and exits `0` = OK / `1` = FAIL. They're spawned
  by `tests/integration/` (the `integration` and `sitl` marker tiers) *and* runnable by
  hand to watch or debug:
  ```bash
  env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
      python scripts/smoke_vehicle.py --headless
  ```
- **`gen_isaac_lsp.py`** — regenerate the `.lsp/` Isaac type-stub overlay (run after every
  `uv sync`; see CLAUDE.md).
- **`direct_actuator_test.sh`** — dev driver: flies the `isaacflight-sitl-launch` rig with
  an external controller (default: apl20) and asserts the craft settles near a setpoint.
  The controller / setpoint / params are overridable env vars.

## The litmus test for a new runnable

- A **user** runs it as a product feature → `[project.scripts]` (`isaacflight.apps`).
- A **learner** runs it for a verdict or metric → `src/isaacflight/examples/`.
- A **developer / CI** runs it as a check or build step → **here**.
- A **downstream client** copies it → `getting-started/`.
