"""Render a perception-aware-tracking rollout to a GIF.

Pure numpy + matplotlib, NO Isaac: it reads the geometry `play_track.py --dump` records
(one .npz) and animates it, so the GIF can be re-styled without re-booting the sim. Two
panels:
  * left  — top-down: the DRIFTING target (star), its moving orbit circle, the drone
            + trail, and the camera FOV wedge (green = target in view, amber = out).
  * right — the camera->target angle vs. time against the FOV edge: measured perception.

    env -u PYTHONPATH uv run python viz_track.py <rollout.npz> <out.gif>
"""

from __future__ import annotations

import argparse

import matplotlib as mpl

mpl.use("Agg")  # headless render
from matplotlib import animation
from matplotlib.patches import Circle, Wedge
import matplotlib.pyplot as plt
import numpy as np

# Shared palette (isaacflight docs/visualization.md): one vocabulary across every
# example's headline figure -- keep viz_race.py in step.
HERO = "royalblue"  # the featured drone + its trail
SUCCESS = "limegreen"  # in-spec event colour (target inside the FOV cone)
BREACH = "darkorange"  # out-of-spec event colour (target left the cone)
TARGET = "crimson"  # the landmark being tracked


def _quat_rotate_x(quat: np.ndarray) -> np.ndarray:
    """World xy heading of the body +x axis, from quats (..., 4) xyzw -> (..., 2)."""
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    # first column of R(q): the world image of body +x
    wx = 1.0 - 2.0 * (y * y + z * z)
    wy = 2.0 * (x * y + z * w)
    return np.stack([wx, wy], axis=-1)


def render(npz_path: str, gif_path: str, stride: int = 4, fps: int = 25) -> None:
    """Load a dumped rollout and write the annotated two-panel GIF."""
    d = np.load(npz_path)
    pos, quat = d["pos"], d["quat"]  # (T, K, 3) / (T, K, 4)
    tpos = d["tpos"] if "tpos" in d else np.zeros_like(pos)  # (T, K, 3) moving target
    bearing, fov = d["bearing"], d["fov"]  # (T, K)
    radius = float(d["radius"])
    fov_half = float(d["fov_half_deg"])
    t_all = np.arange(pos.shape[0])
    frames = t_all[::stride]
    cam = _quat_rotate_x(quat)  # (T, K, 2) world heading of the camera
    hero = 0  # the featured env
    contour = float(d["contour_rms"]) if "contour_rms" in d else float("nan")
    lag = float(d["lag_rms"]) if "lag_rms" in d else float("nan")
    keep = float(d["fov_keep"]) if "fov_keep" in d else 100.0 * float(fov.mean())
    head = f"contour {contour * 100:.0f} cm   lag {lag:.2f} m   FOV keep {keep:.1f}%"

    fig, (axo, axb) = plt.subplots(1, 2, figsize=(11, 5.2), width_ratios=[1.05, 1.0])
    fig.suptitle("", fontsize=13, fontweight="bold")

    # --- left: top-down, limits fit the whole drone + target trajectory --------
    hx = np.concatenate([pos[:, hero, 0], tpos[:, hero, 0]])
    hy = np.concatenate([pos[:, hero, 1], tpos[:, hero, 1]])
    m = radius + 0.7
    axo.set_aspect("equal")
    axo.set_xlim(hx.min() - m, hx.max() + m)
    axo.set_ylim(hy.min() - m, hy.max() + m)
    axo.set_xlabel("x [m]")
    axo.set_ylabel("y [m]")
    axo.set_title("perception-aware orbit of a drifting target")
    circ = Circle((0, 0), radius, fill=False, ls="--", color="0.6", lw=1.2, zorder=1)
    axo.add_patch(circ)
    tgtpath = axo.plot([], [], "-", color=TARGET, lw=1.0, alpha=0.4, zorder=2)[0]
    target = axo.plot([], [], "*", ms=17, color=TARGET, zorder=6)[0]
    trail = axo.plot([], [], "-", color=HERO, lw=1.6, alpha=0.8, zorder=3)[0]
    drone = axo.plot([], [], "o", ms=9, color=HERO, zorder=7)[0]
    refpt = axo.plot([], [], "o", ms=7, mfc="none", mec="0.35", mew=1.5, zorder=4)[0]
    wedge = Wedge((0, 0), radius * 1.15, 0, 0, alpha=0.28, color=SUCCESS, zorder=1)
    axo.add_patch(wedge)

    # --- right: camera->target angle vs time -----------------------------------
    axb.set_xlim(0, t_all[-1])
    axb.set_ylim(0, max(fov_half * 1.6, float(bearing[:, hero].max()) * 1.2 + 1))
    axb.set_xlabel("step")
    axb.set_ylabel("camera→target angle [deg]")
    axb.set_title("perception, measured")
    axb.axhspan(0, fov_half, color=SUCCESS, alpha=0.12)
    axb.axhline(
        fov_half, color=SUCCESS, ls="--", lw=1.2, label=f"FOV edge ({fov_half:.0f}°)"
    )
    axb.legend(loc="upper right", fontsize=9)
    bline = axb.plot([], [], "-", color=HERO, lw=1.6)[0]

    def update(t: int):
        p, tp = pos[t, hero], tpos[t, hero]
        lo = max(0, t - 60)
        trail.set_data(pos[lo : t + 1, hero, 0], pos[lo : t + 1, hero, 1])
        drone.set_data([p[0]], [p[1]])
        target.set_data([tp[0]], [tp[1]])
        tgtpath.set_data(tpos[: t + 1, hero, 0], tpos[: t + 1, hero, 1])
        circ.center = (tp[0], tp[1])  # orbit re-centres on the moving target
        refpt.set_data([d["ref"][t, hero, 0]], [d["ref"][t, hero, 1]])
        heading = np.degrees(np.arctan2(cam[t, hero, 1], cam[t, hero, 0]))
        wedge.set_center((p[0], p[1]))
        wedge.set_theta1(heading - fov_half)
        wedge.set_theta2(heading + fov_half)
        wedge.set_color(SUCCESS if bool(fov[t, hero] > 0.5) else BREACH)
        bline.set_data(t_all[: t + 1], bearing[: t + 1, hero])
        fig.suptitle(
            f"RL tracking a drifting target — {head}  bearing {bearing[t, hero]:.1f}°",
            fontsize=13,
            fontweight="bold",
        )
        return trail, drone, target, tgtpath, refpt, wedge, bline

    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    print(f"wrote {gif_path} ({len(frames)} frames)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Render a tracking rollout to a GIF")
    ap.add_argument("npz", help="rollout dump from play_track.py --dump")
    ap.add_argument("gif", help="output .gif path")
    ap.add_argument("--stride", type=int, default=4, help="use every Nth step")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    render(args.npz, args.gif, stride=args.stride, fps=args.fps)
