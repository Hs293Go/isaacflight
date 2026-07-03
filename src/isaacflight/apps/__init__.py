"""isaacflight.apps -- prod-ready, user-facing runnable tools (console entry points).

Unlike `isaacflight.examples` (pedagogical demos, each with a scripted outcome), these
are first-class product commands a user runs interactively. They are declared in the
`[project.scripts]` table and run via the installed command -- e.g.
`uv run isaacflight-sitl-launch` -- not `python -m`.
"""
