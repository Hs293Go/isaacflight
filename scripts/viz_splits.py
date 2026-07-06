"""Render the GPU-parallel classical sweep to a GIF -- many drones, one racing circuit.

Pure numpy + matplotlib, NO Isaac. Reads `classical_sweep --dump` (rec / ref / ts /
rec_rms) and animates the recorded drones tracking the min-snap circuit, coloured by
its tracking RMS. Follows the shared grammar (docs/visualization.md), the scene in 3D
so the closed 3D circuit reads as a maneuver in space (and the drones' drift off it
shows):
  * left  -- drones flying the circuit in 3D (dashed = min-snap ref), coloured by how
             tightly each gain vector HUGS it -- the GPU-parallel classical sweep, seen.
  * right -- each drone's tracking error vs time.

    uv run --with matplotlib python scripts/viz_splits.py dump.npz out.gif
"""

from __future__ import annotations

import argparse
from pathlib import Path

from _gifopt import delta_encode  # noqa: PLC2701  (sibling helper, not an API)
import matplotlib as mpl

mpl.use("Agg")  # headless render
from matplotlib import animation, cm, colors
import matplotlib.pyplot as plt
import numpy as np

LANDMARK = "0.55"  # the min-snap reference (dashed)


def render(npz_path: str, gif_path: str, stride: int = 4, fps: int = 25) -> None:
    """Load a sweep dump and write the parallel circuit GIF (3D scene)."""
    d = np.load(npz_path)
    rec, ref, ts = d["rec"], d["ref"], d["ts"]  # (T, K, 3) / (T, 3) / (T,)
    rms = d["rec_rms"]  # (K,) per-drone tracking RMS [m]
    t_all = np.arange(rec.shape[0])
    frames = t_all[::stride]
    k_n = rec.shape[1]
    hero = int(np.argmin(np.where(np.isfinite(rms), rms, np.inf)))
    best_cm = float(rms[hero]) * 100.0
    # Colour each drone by its tracking RMS in cm (viridis_r: tight hug -> bright);
    # the same scale colours BOTH panels and the colorbar (no m-vs-cm mismatch).
    rms_cm = rms * 100.0
    fin = np.isfinite(rms_cm)
    norm = colors.Normalize(rms_cm[fin].min(), np.quantile(rms_cm[fin], 0.9))
    cmap = plt.get_cmap("viridis_r")
    col = [cmap(norm(r)) if np.isfinite(r) else (0.8, 0.8, 0.8, 1.0) for r in rms_cm]

    fig = plt.figure(figsize=(13, 6.2), constrained_layout=True)
    axc = fig.add_subplot(1, 2, 1, projection="3d")
    axe = fig.add_subplot(1, 2, 2)
    # One plain suptitle carries the message; the panels keep axis labels only
    # (subplot titles added noise, and the count/argmin now live here + in the legend).
    fig.suptitle(
        f"{k_n} drones, one (ESKF, PD) gain vector each -- coloured by tracking RMS",
        fontsize=13,
        fontweight="bold",
    )

    # --- left: the circuit in 3D, near-true aspect (the saddle is genuinely 3D:
    # y spans ~+/-1.2 m -- a hardcoded +/-0.3 clipped the circuit out of the box);
    # sparse y ticks, and the z aspect boosted so the Split-S verticality reads. ---
    pad = 0.5
    yl = float(max(-ref[:, 1].min(), ref[:, 1].max())) + 0.3  # data-driven half-range
    axc.plot(ref[:, 0], ref[:, 1], ref[:, 2], "--", color=LANDMARK, lw=1.6, label="ref")
    axc.set_xlim(ref[:, 0].min() - pad, ref[:, 0].max() + pad)
    axc.set_ylim(-yl, yl)
    axc.set_zlim(ref[:, 2].min() - pad, ref[:, 2].max() + pad)
    axc.set_xlabel("x [m]")
    axc.set_ylabel("y [m]")
    axc.set_zlabel("z [m]")
    axc.set_yticks([-1.0, 0.0, 1.0])
    axc.set_proj_type("ortho")  # no perspective bulge: near geometry stays boxed
    # STATIC camera: a per-frame orbit changed every pixel of the panel each frame,
    # defeating GIF delta encoding (~4.6x the bytes). Depth reads from the ortho box
    # aspect + the trails instead.
    axc.view_init(elev=18, azim=-68)
    axc.set_box_aspect((
        float(ref[:, 0].ptp()) + 2 * pad,
        2 * yl,
        (float(ref[:, 2].ptp()) + 2 * pad) * 1.45,
    ))
    axc.legend(loc="upper left", fontsize=9)
    sm = cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    fig.colorbar(sm, ax=axc, label="tracking RMS [cm]", fraction=0.025, pad=0.10)
    lw = [2.4 if i == hero else 1.2 for i in range(k_n)]  # the argmin stands out
    trails = [
        axc.plot([], [], [], "-", color=col[i], lw=lw[i], alpha=0.8)[0]
        for i in range(k_n)
    ]
    dots = [
        axc.plot([], [], [], "o", color=col[i], ms=7 if i == hero else 5)[0]
        for i in range(k_n)
    ]

    # --- right: tracking error vs time -----------------------------------------
    err = np.linalg.norm(rec - ref[:, None, :], axis=-1) * 100.0  # (T, K) cm
    axe.set_xlim(0, float(ts[-1]))
    axe.set_ylim(0, float(np.nanquantile(err, 0.98)) + 1)
    axe.set_xlabel("time [s]")
    axe.set_ylabel("tracking error [cm]")
    elines = [
        axe.plot(
            [],
            [],
            "-",
            color=col[i],
            lw=lw[i],
            alpha=1.0 if i == hero else 0.6,
            zorder=3 if i == hero else 2,
            label=f"best of these {k_n}: {best_cm:.1f} cm RMS" if i == hero else None,
        )[0]
        for i in range(k_n)
    ]
    axe.legend(loc="upper right", fontsize=9)

    def update(t: int):
        lo = max(0, t - 250)  # ~2.5 s trail: long enough to trace the loop being flown
        for i in range(k_n):
            trails[i].set_data_3d(
                rec[lo : t + 1, i, 0], rec[lo : t + 1, i, 1], rec[lo : t + 1, i, 2]
            )
            dots[i].set_data_3d([rec[t, i, 0]], [rec[t, i, 1]], [rec[t, i, 2]])
            elines[i].set_data(ts[: t + 1], err[: t + 1, i])
        return [*trails, *dots, *elines]

    anim = animation.FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(gif_path, writer=animation.PillowWriter(fps=fps), dpi=90)
    plt.close(fig)
    delta_encode(gif_path)
    size_mb = Path(gif_path).stat().st_size / 1e6
    print(f"wrote {gif_path} ({len(frames)} frames, {size_mb:.1f} MB)", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Render the parallel sweep circuit GIF")
    ap.add_argument("npz", help="dump from classical_sweep --dump")
    ap.add_argument("gif", help="output .gif path")
    ap.add_argument("--stride", type=int, default=4, help="use every Nth step")
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    render(args.npz, args.gif, stride=args.stride, fps=args.fps)
