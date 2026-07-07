"""Render a perception-aware-tracking rollout to a GIF.

Pure numpy + matplotlib, NO Isaac: it reads the geometry `play_track.py --dump` records
(one .npz) and animates it, so the GIF can be re-styled without re-booting the sim. Two
panels:
  * left  — the scene in 3D: the DRIFTING target (star) and its path, the translating
            orbit ring, the drone + trail, and the camera FOV cone drawn from the body
            +x axis (green = target in view, amber = out).
  * right — the camera->target angle vs. time against the FOV edge: measured perception.

    env -u PYTHONPATH uv run python viz_track.py <rollout.npz> <out.gif>
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import subprocess  # noqa: S404  (ffmpeg re-encode of our own render)

import matplotlib as mpl

mpl.use("Agg")  # headless render
from matplotlib import animation
import matplotlib.pyplot as plt
import numpy as np

# Shared palette (isaacflight docs/visualization.md): one vocabulary across every
# example's headline figure -- keep viz_race.py in step.
HERO = "royalblue"  # the featured drone + its trail
SUCCESS = "limegreen"  # in-spec event colour (target inside the FOV cone)
BREACH = "darkorange"  # out-of-spec event colour (target left the cone)
TARGET = "crimson"  # the landmark being tracked
LANDMARK = "0.55"  # reference geometry (dashed)

_CONE_EDGES = 10  # generator lines drawn on the FOV cone


def _quat_to_matrix(quat: np.ndarray) -> np.ndarray:
    """Rotation matrix (3, 3) from one (4,) xyzw quaternion (body -> world)."""
    x, y, z, w = quat
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def _cone_lines(
    apex: np.ndarray, axis: np.ndarray, half_deg: float, length: float
) -> tuple[np.ndarray, np.ndarray]:
    """FOV cone as line data: (generators, rim), each (N, 3) with NaN breaks.

    The cone opens `half_deg` about `axis` from `apex`; `length` is the slant reach
    along the axis. Line-based (not a surface) so per-frame updates stay cheap.
    """
    a = axis / max(np.linalg.norm(axis), 1e-9)
    up = np.array([0.0, 0.0, 1.0]) if abs(a[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    u = np.cross(a, up)
    u /= max(np.linalg.norm(u), 1e-9)
    v = np.cross(a, u)
    centre = apex + length * np.cos(np.radians(half_deg)) * a
    r = length * np.sin(np.radians(half_deg))
    theta = np.linspace(0.0, 2 * np.pi, 33)
    rim = centre + r * (np.outer(np.cos(theta), u) + np.outer(np.sin(theta), v))
    gen = []
    for th in np.linspace(0.0, 2 * np.pi, _CONE_EDGES, endpoint=False):
        tip = centre + r * (np.cos(th) * u + np.sin(th) * v)
        gen += [apex, tip, np.full(3, np.nan)]
    return np.asarray(gen), rim


def render(npz_path: str, gif_path: str, stride: int = 4, fps: int = 25) -> None:
    """Load a dumped rollout and write the annotated two-panel GIF (3D scene)."""
    d = np.load(npz_path)
    pos, quat = d["pos"], d["quat"]  # (T, K, 3) / (T, K, 4)
    tpos = d["tpos"] if "tpos" in d else np.zeros_like(pos)  # (T, K, 3) moving target
    bearing, fov = d["bearing"], d["fov"]  # (T, K)
    radius = float(d["radius"])
    alt = float(d["alt"]) if "alt" in d else float(pos[..., 2].mean())
    fov_half = float(d["fov_half_deg"])
    t_all = np.arange(pos.shape[0])
    frames = t_all[::stride]
    hero = 0  # the featured env
    contour = float(d["contour_rms"]) if "contour_rms" in d else float("nan")
    lag = float(d["lag_rms"]) if "lag_rms" in d else float("nan")
    keep = float(d["fov_keep"]) if "fov_keep" in d else 100.0 * float(fov.mean())

    fig = plt.figure(figsize=(13.5, 5.8), constrained_layout=True)
    axo = fig.add_subplot(1, 2, 1, projection="3d")
    axb = fig.add_subplot(1, 2, 2)
    fig.get_layout_engine().set(wspace=0.12)  # keep the 3D z label off panel 2
    # One plain suptitle carries the verdict; the panels keep axis labels only.
    fig.suptitle(
        f"RL tracking a drifting target — contour {contour * 100:.0f} cm   "
        f"lag {lag:.2f} m   FOV keep {keep:.1f}%",
        fontsize=13,
        fontweight="bold",
    )

    # --- left: the scene in 3D, near-true aspect (z lightly boosted) -----------
    hx = np.concatenate([pos[:, hero, 0], tpos[:, hero, 0]])
    hy = np.concatenate([pos[:, hero, 1], tpos[:, hero, 1]])
    m = 1.0  # tight margins: the orbit + drift, not empty floor
    zmax = float(pos[:, hero, 2].max()) + 0.6
    axo.set_xlim(hx.min() - m, hx.max() + m)
    axo.set_ylim(hy.min() - m, hy.max() + m)
    axo.set_zlim(0.0, zmax)
    axo.set_xlabel("x [m]")
    axo.set_ylabel("y [m]")
    axo.set_zlabel("z [m]")
    axo.set_proj_type("ortho")  # no perspective bulge: near geometry stays boxed
    # STATIC camera (a per-frame orbit would defeat GIF delta encoding -- see
    # docs/visualization.md); depth reads from the box aspect + the moving cone.
    axo.view_init(elev=24, azim=-58)
    axo.set_box_aspect((float(hx.ptp()) + 2 * m, float(hy.ptp()) + 2 * m, zmax * 2.2))

    theta = np.linspace(0.0, 2 * np.pi, 65)
    ring = axo.plot(
        [], [], [], "--", color=LANDMARK, lw=1.2, label="orbit ref", zorder=1
    )[0]
    tgtpath = axo.plot([], [], [], "-", color=TARGET, lw=1.0, alpha=0.4, zorder=2)[0]
    target = axo.plot([], [], [], "*", ms=15, color=TARGET, label="target", zorder=6)[0]
    trail = axo.plot([], [], [], "-", color=HERO, lw=1.6, alpha=0.8, zorder=3)[0]
    drone = axo.plot([], [], [], "o", ms=8, color=HERO, label="drone", zorder=7)[0]
    refpt = axo.plot([], [], [], "o", ms=6, mfc="none", mec="0.35", mew=1.4)[0]
    cone_gen = axo.plot([], [], [], "-", color=SUCCESS, lw=0.9, alpha=0.45, zorder=4)[0]
    cone_rim = axo.plot([], [], [], "-", color=SUCCESS, lw=1.4, alpha=0.6, zorder=4)[0]
    axo.legend(loc="upper left", fontsize=9)

    # --- right: camera->target angle vs time -----------------------------------
    axb.set_xlim(0, t_all[-1])
    axb.set_ylim(0, max(fov_half * 1.6, float(bearing[:, hero].max()) * 1.2 + 1))
    axb.set_xlabel("step")
    axb.set_ylabel("camera→target angle [deg]")
    axb.axhspan(0, fov_half, color=SUCCESS, alpha=0.12)
    axb.axhline(
        fov_half, color=SUCCESS, ls="--", lw=1.2, label=f"FOV edge ({fov_half:.0f}°)"
    )
    axb.legend(loc="upper right", fontsize=9)
    bline = axb.plot([], [], "-", color=HERO, lw=1.6)[0]

    def update(t: int):
        p, tp = pos[t, hero], tpos[t, hero]
        lo = max(0, t - 250)
        trail.set_data_3d(
            pos[lo : t + 1, hero, 0], pos[lo : t + 1, hero, 1], pos[lo : t + 1, hero, 2]
        )
        drone.set_data_3d([p[0]], [p[1]], [p[2]])
        rf = d["ref"][t, hero]
        refpt.set_data_3d([rf[0]], [rf[1]], [rf[2]])
        target.set_data_3d([tp[0]], [tp[1]], [tp[2]])
        tgtpath.set_data_3d(
            tpos[: t + 1, hero, 0], tpos[: t + 1, hero, 1], tpos[: t + 1, hero, 2]
        )
        ring.set_data_3d(  # the reference ring translates with the drifting target
            tp[0] + radius * np.cos(theta),
            tp[1] + radius * np.sin(theta),
            np.full_like(theta, alt),
        )
        # FOV cone from the body +x camera axis, reaching just past the target
        axis = _quat_to_matrix(quat[t, hero]) @ np.array([1.0, 0.0, 0.0])
        reach = 1.15 * float(np.linalg.norm(tp - p))
        gen, rim = _cone_lines(p, axis, fov_half, reach)
        cone_gen.set_data_3d(gen[:, 0], gen[:, 1], gen[:, 2])
        cone_rim.set_data_3d(rim[:, 0], rim[:, 1], rim[:, 2])
        colour = SUCCESS if bool(fov[t, hero] > 0.5) else BREACH
        cone_gen.set_color(colour)
        cone_rim.set_color(colour)
        bline.set_data(t_all[: t + 1], bearing[: t + 1, hero])
        return trail, drone, refpt, target, tgtpath, ring, cone_gen, cone_rim, bline

    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps))
    plt.close(fig)
    _delta_encode(gif_path)
    size_mb = Path(gif_path).stat().st_size / 1e6
    print(f"wrote {gif_path} ({len(frames)} frames, {size_mb:.1f} MB)", flush=True)


def _delta_encode(gif_path: str, max_colors: int = 128) -> None:
    """Shrink the GIF in place with ffmpeg's per-rectangle delta re-encode.

    Pillow stores every frame whole; with the static camera only the moving artists
    change per frame, so the diff-mode palette pass cuts the file 2-4x with no
    visible loss on flat-colour matplotlib output. A silent no-op without ffmpeg.
    (This mirrors the repo's scripts/_gifopt.py; duplicated because this project is
    a standalone downstream client by design.)
    """
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        return
    src, tmp = Path(gif_path), Path(gif_path + ".opt")
    filt = (
        f"[0:v]split[a][b];[a]palettegen=stats_mode=diff:max_colors={max_colors}[p];"
        "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle"
    )
    res = subprocess.run(  # noqa: S603
        [
            ffmpeg,
            "-y",
            "-loglevel",
            "error",
            "-i",
            str(src),
            "-f",
            "gif",
            "-filter_complex",
            filt,
            str(tmp),
        ],
        check=False,
    )
    if res.returncode == 0 and 0 < tmp.stat().st_size < src.stat().st_size:
        tmp.replace(src)
    else:
        tmp.unlink(missing_ok=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Render a tracking rollout to a GIF")
    ap.add_argument("npz", help="rollout dump from play_track.py --dump")
    ap.add_argument("gif", help="output .gif path")
    ap.add_argument("--stride", type=int, default=4, help="use every Nth step")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    render(args.npz, args.gif, stride=args.stride, fps=args.fps)
