"""Render a racing rollout to a GIF — the annotated counterpart to the RTX FPV clip.

Pure numpy + matplotlib, NO Isaac: it reads the geometry `race_eval --dump` records (one
.npz) and animates it, so the GIF re-styles without re-booting the sim. Two panels, per
the shared visualization grammar (docs/visualization.md):
  * left  — the course in 3D: gate windows drawn as vertical frames (green = start,
            orange = rest), the hero drone + trail threading them, the NEXT gate lit
            green. Faint ghosts are sibling envs from the same GPU-parallel batch.
  * right — gates passed vs time (the hero's staircase) against the full-batch mean.

    env -u PYTHONPATH uv run python scripts/viz_race.py <rollout.npz> <out.gif>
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
HERO = "royalblue"  # the featured drone + its trail
GHOST = "0.75"  # sibling envs from the same batch
SUCCESS = "limegreen"  # in-spec event colour (the next gate; the start gate)
LANDMARK = "#e8710a"  # racing-orange gate windows


def _quat_rotate_x(quat: np.ndarray) -> np.ndarray:
    """World direction of the body +x axis, from quats (..., 4) xyzw -> (..., 3)."""
    x, y, z, w = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    wx = 1.0 - 2.0 * (y * y + z * z)  # first column of R(q): world image of body +x
    wy = 2.0 * (x * y + z * w)
    wz = 2.0 * (x * z - y * w)
    return np.stack([wx, wy, wz], axis=-1)


def _gate_frame(gate_pos: np.ndarray, gate_yaw: float, size: float) -> np.ndarray:
    """(5, 3) closed loop of one gate's window: a vertical square facing `gate_yaw`."""
    half = size / 2.0
    lat = np.array([-np.sin(gate_yaw), np.cos(gate_yaw), 0.0])  # in-plane, lateral
    up = np.array([0.0, 0.0, 1.0])
    corners = [
        gate_pos + half * (sl * lat + su * up)
        for sl, su in ((-1, -1), (1, -1), (1, 1), (-1, 1), (-1, -1))
    ]
    return np.asarray(corners)


def render(npz_path: str, gif_path: str, stride: int = 4, fps: int = 25) -> None:
    """Load a dumped rollout and write the annotated two-panel GIF (3D course)."""
    d = np.load(npz_path)
    pos, gates, nxt = d["pos"], d["gates"], d["next_gate"]  # (T,K,3) / (T,K) / (T,K)
    gate_pos, gate_yaw = d["gate_pos"], d["gate_yaw"]  # (G, 3) / (G,)
    gate_size = float(d["gate_size"])
    dt = float(d["dt"])
    nose_dir = _quat_rotate_x(d["quat"])  # (T, K, 3) world direction of the nose
    t_all = np.arange(pos.shape[0])
    frames = t_all[::stride]
    ng = gate_pos.shape[0]
    loops = [_gate_frame(gate_pos[g], float(gate_yaw[g]), gate_size) for g in range(ng)]
    # Feature the best recorded env (a survivor climbing steadily); the rest are ghosts.
    hero = int(gates[-1].argmax())
    # Authoritative full-batch metrics from the eval for the caption -- fixed,
    # so the headline matches race_eval, not the few-env viz sample.
    mean_gates = float(d["mean_gates"])
    survival = float(d["survival"])
    peak = float(d["peak"])

    fig = plt.figure(figsize=(13.5, 5.8), constrained_layout=True)
    axc = fig.add_subplot(1, 2, 1, projection="3d")
    axg = fig.add_subplot(1, 2, 2)
    fig.get_layout_engine().set(wspace=0.12)  # keep the 3D z label off panel 2
    # One plain suptitle carries the verdict; the panels keep axis labels only.
    fig.suptitle(
        f"RL racing — mean {mean_gates:.1f} gates   survival {survival:.0f}%   "
        f"peak {peak:.0f}",
        fontsize=13,
        fontweight="bold",
    )

    # --- left: the course in 3D, near-true aspect (z lightly boosted) ------------
    pad = 1.0
    xs = np.concatenate([gate_pos[:, 0], pos[:, hero, 0]])
    ys = np.concatenate([gate_pos[:, 1], pos[:, hero, 1]])
    zmax = float(max(gate_pos[:, 2].max() + gate_size / 2, pos[:, hero, 2].max())) + 0.4
    axc.set_xlim(xs.min() - pad, xs.max() + pad)
    axc.set_ylim(ys.min() - pad, ys.max() + pad)
    axc.set_zlim(0.0, zmax)
    axc.set_xlabel("x [m]")
    axc.set_ylabel("y [m]")
    axc.set_zlabel("z [m]")
    axc.set_proj_type("ortho")  # no perspective bulge: near geometry stays boxed
    # STATIC camera (a per-frame orbit would defeat GIF delta encoding); depth reads
    # from the box aspect + the drone weaving through the vertical frames.
    axc.view_init(elev=26, azim=-55)
    axc.set_box_aspect((
        float(xs.ptp()) + 2 * pad,
        float(ys.ptp()) + 2 * pad,
        zmax * 1.6,
    ))
    for g in range(ng):  # static windows: gate 0 green (start), the rest racing-orange
        colour = SUCCESS if g == 0 else LANDMARK
        axc.plot(
            loops[g][:, 0],
            loops[g][:, 1],
            loops[g][:, 2],
            "-",
            color=colour,
            lw=2.2,
            alpha=0.55,
        )
        axc.text(
            float(gate_pos[g, 0]),
            float(gate_pos[g, 1]),
            float(gate_pos[g, 2] + gate_size / 2 + 0.12),
            f"{g}",
            color="0.4",
            fontsize=8,
            ha="center",
        )
    # the gate the hero is threading, lit green (the event-coloured element)
    nextseg = axc.plot([], [], [], "-", color=SUCCESS, lw=3.4, alpha=0.95)[0]
    ghosts = axc.plot([], [], [], "o", ms=4, color=GHOST, alpha=0.6)[0]
    trail = axc.plot([], [], [], "-", color=HERO, lw=1.6, alpha=0.8)[0]
    drone = axc.plot([], [], [], "o", ms=8, color=HERO)[0]
    nose = axc.plot([], [], [], "-", color=HERO, lw=1.8)[0]  # heading tick

    # --- right: gates passed vs time ----------------------------------------------
    axg.set_xlim(0, t_all[-1] * dt)
    axg.set_ylim(0, max(peak, float(gates[:, hero].max())) * 1.15 + 1)
    axg.set_xlabel("time [s]")
    axg.set_ylabel("gates passed")
    axg.axhline(
        mean_gates, color="0.5", ls="--", lw=1.2, label=f"batch mean ({mean_gates:.1f})"
    )
    axg.legend(loc="upper left", fontsize=9)
    gline = axg.plot([], [], "-", color=HERO, lw=1.8, drawstyle="steps-post")[0]

    def update(t: int):
        p = pos[t]
        lo = max(0, t - 250)  # ~2.5 s trail: long enough to show the line being flown
        trail.set_data_3d(
            pos[lo : t + 1, hero, 0], pos[lo : t + 1, hero, 1], pos[lo : t + 1, hero, 2]
        )
        drone.set_data_3d([p[hero, 0]], [p[hero, 1]], [p[hero, 2]])
        h = 0.55 * nose_dir[t, hero]
        nose.set_data_3d(
            [p[hero, 0], p[hero, 0] + h[0]],
            [p[hero, 1], p[hero, 1] + h[1]],
            [p[hero, 2], p[hero, 2] + h[2]],
        )
        others = [k for k in range(p.shape[0]) if k != hero]
        ghosts.set_data_3d(p[others, 0], p[others, 1], p[others, 2])
        g = int(nxt[t, hero]) % ng  # the gate the hero is currently threading
        nextseg.set_data_3d(loops[g][:, 0], loops[g][:, 1], loops[g][:, 2])
        gline.set_data(t_all[: t + 1] * dt, gates[: t + 1, hero])
        return trail, drone, nose, ghosts, nextseg, gline

    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    delta_encode(gif_path)
    print(f"wrote {gif_path} ({len(frames)} frames)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Render a racing rollout to a GIF")
    ap.add_argument("npz", help="rollout dump from race_eval --dump")
    ap.add_argument("gif", help="output .gif path")
    ap.add_argument("--stride", type=int, default=4, help="use every Nth step")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    render(args.npz, args.gif, stride=args.stride, fps=args.fps)
