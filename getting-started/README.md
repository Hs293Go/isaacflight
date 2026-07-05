# isaacflight — getting started

**Out-of-tree** consumer examples: minimal projects that use isaacflight the way a real
downstream client would — through its **public API only**, each a self-contained project you
can copy wholesale.

Each track is its **own independent uv project** (its own `pyproject.toml`, lockfile, and
`.venv`, consuming isaacflight as an editable path dependency). There is deliberately **no
project at this umbrella level** — `cd` into a track and work there:

| Track | What it does | Groups |
|---|---|---|
| [`rl/`](rl/) | RL via the public `Task` API — Tier 1 hover, Tier 2 perception-aware target tracking (vs. an MPC) | `isaaclab` |
| [`sitl/`](sitl/) | PX4 SITL flies the Isaac drone over MAVLink HIL (AUTO.TAKEOFF) | `isaaclab` + `sitl` (+ a PX4 build) |

```bash
# RL track — from getting-started/rl/
env -u PYTHONPATH uv sync --group isaaclab
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab \
    python -u train_hover.py --headless

# SITL track — from getting-started/sitl/ (needs a built PX4-Autopilot)
env -u PYTHONPATH uv sync --group isaaclab --group sitl
env -u PYTHONPATH OMNI_KIT_ACCEPT_EULA=YES uv run --group isaaclab --group sitl \
    python -u fly_hover.py --headless
```

**Why independent projects, not a uv workspace.** A workspace would share one `.venv` (Isaac
Sim installed once), but it stops each track from being a copy-me-and-go client — and fidelity
to a real downstream consumer is the whole point. Pay the disk cost; keep each track
self-contained.
