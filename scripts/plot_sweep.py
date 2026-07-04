"""Plot a classical_sweep dump (.npz): the (ESKF, PD) gain -> mission-score landscape.

Isaac-free (numpy + matplotlib). Six panels: the four knobs' marginal sensitivity (score
vs each, with a best-in-bin envelope) and the two interaction planes (controller kp x
kv, estimator R x accel-noise) as min-score heatmaps. The optimum is starred. The score
is classical_nav's own objective: (waypoints_missed) + tanh(mean_error/2), so score < 1
means a tuning flew the WHOLE mission and the fraction is just its tracking tiebreak.

    env -u PYTHONPATH uv run --with matplotlib python scripts/plot_sweep.py \
        <dump.npz> --out sweep.png
"""

from __future__ import annotations

import argparse

import matplotlib as mpl

mpl.use("Agg")  # render to a file, no display
import matplotlib.pyplot as plt
import numpy as np


def _scatter(ax, x, score, vmax, logx, xlabel, best):
    """Score vs one knob: points + a best-in-bin envelope + the starred optimum."""
    ax.scatter(x, np.minimum(score, vmax), s=4, alpha=0.25, c="0.6", linewidths=0)
    edges = (np.geomspace if logx else np.linspace)(x.min(), x.max(), 20)
    idx = np.clip(np.digitize(x, edges), 1, len(edges) - 1)
    lo = np.array([
        score[idx == b].min() if (idx == b).any() else np.nan for b in range(1, 20)
    ])
    ctr = np.sqrt(edges[:-1] * edges[1:]) if logx else 0.5 * (edges[:-1] + edges[1:])
    ax.plot(ctr, lo, "-o", ms=3, color="C0", label="best in bin")
    ax.scatter(
        [x[best]], [score[best]], marker="*", s=220, c="crimson", zorder=5, label="best"
    )
    if logx:
        ax.set_xscale("log")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mission score (lower=better; <1 completes)")
    ax.set_ylim(0, vmax)


def _heatmap(ax, x, y, score, logx, logy, xlabel, ylabel, best, vmax):
    """Min tracking error per (x, y) bin -- the interaction landscape."""
    hb = ax.hexbin(
        x,
        y,
        C=score,
        reduce_C_function=np.min,
        gridsize=22,
        xscale="log" if logx else "linear",
        yscale="log" if logy else "linear",
        cmap="viridis_r",
        vmax=vmax,
    )
    ax.scatter([x[best]], [y[best]], marker="*", s=260, c="crimson", zorder=5)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    return hb


def main():
    """Load the dump, draw the six-panel landscape, and write the figure."""
    parser = argparse.ArgumentParser(description="plot a classical_sweep .npz")
    parser.add_argument("npz")
    parser.add_argument("--out", default="sweep.png")
    args = parser.parse_args()

    d = np.load(args.npz)
    score = d["score"].astype(float)
    ok = np.isfinite(score)
    best = int(np.argmin(np.where(ok, score, np.inf)))
    vmax = float(np.quantile(score[ok], 0.9))  # clip the tail -> near-optimum structure
    ps, an = d["pos_meas_std"], d["accel_noise_density"]
    kp, kv = d["kp_scale"], d["kv_scale"]
    reached = d["reached"].astype(int)
    n_wp = int(reached.max())
    n_all = int((reached >= n_wp).sum())

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    _scatter(ax[0, 0], ps, score, vmax, True, "ESKF position-meas std (R)", best)
    _scatter(ax[0, 1], an, score, vmax, True, "ESKF accel noise density", best)
    _scatter(ax[1, 0], kp, score, vmax, False, "PD kp scale (x base)", best)
    _scatter(ax[1, 1], kv, score, vmax, False, "PD kv scale (x base)", best)
    hb1 = _heatmap(
        ax[0, 2], kp, kv, score, False, False, "kp scale", "kv scale", best, vmax
    )
    ax[0, 2].set_title("controller plane")
    hb2 = _heatmap(
        ax[1, 2], ps, an, score, True, True, "pos-meas std", "accel noise", best, vmax
    )
    ax[1, 2].set_title("estimator plane")
    fig.colorbar(hb1, ax=ax[0, 2], label="min score")
    fig.colorbar(hb2, ax=ax[1, 2], label="min score")
    ax[0, 0].legend(loc="upper right", fontsize=8)

    fig.suptitle(
        f"Classical gain sweep on classical_nav's mission -- {score.size} (ESKF, PD) "
        f"tunings, {n_all} flew all {n_wp} waypoints\n"
        f"best reaches {reached[best]}/{n_wp} (score {score[best]:.2f}) at "
        f"pos_std={ps[best]:.2f}, accel_nd={an[best]:.2f}, "
        f"kp x{kp[best]:.2f}, kv x{kv[best]:.2f}",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(args.out, dpi=130)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
