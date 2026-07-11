"""Render a slung-payload rollout to a GIF — the load on its ring, in the wind.

Pure numpy + matplotlib, NO Isaac: it reads the geometry `slung_track --dump` or
`slung_eval --dump` records (one .npz — classical cascade and RL policy share the
schema) and animates it per the shared visualization grammar (docs/visualization.md):
  * left  — the scene in 3D: the payload's reference ring, the hero env (the HARDEST
            wind climate) as drone + cable + payload with a fading payload trail —
            cable and payload flip green -> amber the moment the payload strays more
            than 10 cm off its reference. Faint ghosts are the payloads of the other
            wind conditions, same batch.
  * right — the one scalar the task optimizes: the hero's |payload - ref| vs time,
            against the report gate (0.2 m) and the hero climate's full-batch RMS.

    env -u PYTHONPATH uv run python scripts/viz_slung.py <rollout.npz> <out.gif>
"""

from __future__ import annotations

import argparse

from _gifopt import delta_encode  # noqa: PLC2701  (sibling helper, not an API)
import matplotlib as mpl

mpl.use("Agg")  # headless render
from matplotlib import animation
import matplotlib.pyplot as plt
import numpy as np

# Shared palette (docs/visualization.md): one vocabulary across the examples.
HERO = "royalblue"  # the featured env's drone + payload trail
GHOST = "0.75"  # sibling envs from the same batch
SUCCESS = "limegreen"  # in-spec event colour (payload within 10 cm of its reference)
BREACH = "darkorange"  # out-of-spec event colour
LANDMARK = "#e8710a"  # the reference ring (the task's landmark)

_EVENT_ERR = 0.10  # cable/payload flip colour beyond this tracking error [m]
_GATE = 0.2  # the report gate both reporters print [m]


def render(npz_path: str, gif_path: str, stride: int = 4, fps: int = 25) -> None:
    """Load a dumped slung rollout and write the annotated two-panel GIF."""
    d = np.load(npz_path)
    payload, drone, err = d["payload"], d["drone"], d["err"]  # (T,C,3) x2, (T,C)
    conds, rms, survival = d["conds"], d["rms"], d["survival"]  # (C,2) / (C,) / (C,)
    radius, alt, dt = float(d["radius"]), float(d["alt"]), float(d["dt"])
    source = str(d["source"])
    t_all = np.arange(payload.shape[0])
    frames = t_all[::stride]
    hero = int((conds[:, 0] + conds[:, 1]).argmax())  # the hardest wind climate
    sp, gs = float(conds[hero, 0]), float(conds[hero, 1])

    fig = plt.figure(figsize=(13.5, 5.8), constrained_layout=True)
    axc = fig.add_subplot(1, 2, 1, projection="3d")
    axe = fig.add_subplot(1, 2, 2)
    fig.get_layout_engine().set(wspace=0.12)  # keep the 3D z label off panel 2
    # One plain suptitle carries the FULL-BATCH verdict (matches the reporters).
    fig.suptitle(
        f"Slung-payload transport — {source}: payload RMS "
        f"{float(rms[0]) * 100:.1f} cm calm → {float(rms[hero]) * 100:.1f} cm at "
        f"{sp:.0f} m/s + {gs:.1f} m/s gusts · survival "
        f"{float(survival.min()) * 100:.0f}%",
        fontsize=13,
        fontweight="bold",
    )

    # --- left: the ring + the hero rig in 3D, near-true aspect -------------------
    pad = 0.6
    lim = radius + pad
    zmax = float(drone[:, hero, 2].max()) + 0.4
    axc.set_xlim(-lim, lim)
    axc.set_ylim(-lim, lim)
    axc.set_zlim(0.0, zmax)
    axc.set_xlabel("x [m]")
    axc.set_ylabel("y [m]")
    axc.set_zlabel("z [m]")
    axc.set_proj_type("ortho")  # no perspective bulge
    # STATIC camera (an orbit would defeat GIF delta encoding); a lowish elevation
    # keeps the vertical cable legible.
    axc.view_init(elev=20, azim=-60)
    axc.set_box_aspect((2 * lim, 2 * lim, zmax * 1.4))
    th = np.linspace(0.0, 2.0 * np.pi, 128)
    axc.plot(  # the payload's reference ring -- the landmark every env shares
        radius * np.cos(th),
        radius * np.sin(th),
        np.full_like(th, alt),
        "-",
        color=LANDMARK,
        lw=2.2,
        alpha=0.55,
    )
    axc.text2D(
        0.02,
        0.95,
        f"hero climate: {sp:.0f} m/s steady (+x) + {gs:.1f} m/s gusts",
        transform=axc.transAxes,
        color="0.4",
        fontsize=9,
    )
    ghosts = axc.plot([], [], [], "o", ms=4, color=GHOST, alpha=0.6)[0]
    trail = axc.plot([], [], [], "-", color=HERO, lw=1.6, alpha=0.8)[0]
    cable = axc.plot([], [], [], "-", color=SUCCESS, lw=2.0)[0]
    load = axc.plot([], [], [], "s", ms=7, color=SUCCESS)[0]
    body = axc.plot([], [], [], "o", ms=8, color=HERO)[0]

    # --- right: the hero's payload tracking error vs its lines --------------------
    axe.set_xlim(0.0, t_all[-1] * dt)
    axe.set_ylim(0.0, max(0.25, float(err[:, hero].max()) * 1.15))
    axe.set_xlabel("time [s]")
    axe.set_ylabel("|payload - ref| [m]")
    axe.axhline(_GATE, color="0.5", ls="--", lw=1.2, label=f"report gate ({_GATE} m)")
    axe.axhline(
        float(rms[hero]),
        color=SUCCESS,
        ls="--",
        lw=1.2,
        label=f"hero-climate RMS ({float(rms[hero]) * 100:.1f} cm)",
    )
    axe.legend(loc="upper left", fontsize=9)
    eline = axe.plot([], [], "-", color=HERO, lw=1.6)[0]

    def update(t: int):
        p, b = payload[t], drone[t]
        lo = max(0, t - 250)  # ~2.5 s payload trail
        trail.set_data_3d(
            payload[lo : t + 1, hero, 0],
            payload[lo : t + 1, hero, 1],
            payload[lo : t + 1, hero, 2],
        )
        body.set_data_3d([b[hero, 0]], [b[hero, 1]], [b[hero, 2]])
        load.set_data_3d([p[hero, 0]], [p[hero, 1]], [p[hero, 2]])
        cable.set_data_3d(
            [b[hero, 0], p[hero, 0]],
            [b[hero, 1], p[hero, 1]],
            [b[hero, 2], p[hero, 2]],
        )
        colour = SUCCESS if float(err[t, hero]) <= _EVENT_ERR else BREACH
        cable.set_color(colour)
        load.set_color(colour)
        others = [k for k in range(p.shape[0]) if k != hero]
        ghosts.set_data_3d(p[others, 0], p[others, 1], p[others, 2])
        eline.set_data(t_all[: t + 1] * dt, err[: t + 1, hero])
        return trail, body, load, cable, ghosts, eline

    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    delta_encode(gif_path)
    print(f"wrote {gif_path} ({len(frames)} frames)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Render a slung-payload rollout to a GIF")
    ap.add_argument("npz", help="rollout dump from slung_track/slung_eval --dump")
    ap.add_argument("gif", help="output .gif path")
    ap.add_argument("--stride", type=int, default=4, help="use every Nth step")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    render(args.npz, args.gif, stride=args.stride, fps=args.fps)
