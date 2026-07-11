"""Shared reference trajectories for the classical examples (Isaac-free: numpy/minsnap).

`classical_nav` tracks one; `classical_sweep` optimizes gains on the SAME one -- both
import from here so the sweep can never drift from the mission it is tuning for.
"""

from __future__ import annotations

import minsnap_trajectories as ms
import numpy as np


def circle(
    dt: float,
    radius: float = 1.5,
    lap_s: float = 8.0,
    alt: float = 1.0,
    laps: int = 2,
    center: tuple[float, float] = (0.0, 0.0),
):
    """Analytic x-y circle at `alt`: the slung-payload reference (the PAYLOAD's ring).

    Starts at angle 0 -- (cx + r, cy, alt) moving +y -- and runs `laps` laps of
    `lap_s` seconds. Returns (ts, pos, vel, acc), each (T, 3) numpy in ENU sampled at
    `dt`; the derivatives are closed-form (a = -w^2 (p - c)), so the feed-forward
    chain is exact rather than spline-fit.
    """
    omega = 2.0 * np.pi / lap_s
    ts = np.arange(0.0, laps * lap_s + dt / 2, dt)
    th = omega * ts
    cx, cy = center
    zeros = np.zeros_like(th)
    pos = np.stack(
        [cx + radius * np.cos(th), cy + radius * np.sin(th), np.full_like(th, alt)],
        axis=-1,
    )
    vel = radius * omega * np.stack([-np.sin(th), np.cos(th), zeros], axis=-1)
    acc = -radius * omega**2 * np.stack([np.cos(th), np.sin(th), zeros], axis=-1)
    return ts, pos, vel, acc


def split_s(dt: float):
    """Min-snap Split-S: fly +x high, descending half-loop, exit -x low.

    The racing-classic maneuver as a min-snap spline through a lead-in, a descending
    half-loop (right semicircle in the x-z plane, radius r), and a lead-out. Returns
    (ts, pos, vel, acc) -- each (T, 3) numpy in ENU, sampled at `dt`; built in ~3 ms.
    """
    r, zc = 1.5, 2.5  # half-loop radius [m], centre altitude [m]
    th = np.deg2rad([90, 60, 30, 0, -30, -60, -90])  # top -> right -> bottom
    loop = [(r * np.cos(t), 0.0, zc + r * np.sin(t)) for t in th]
    corners = [(-3.0, 0.0, zc + r), *loop, (-3.0, 0.0, zc - r)]  # lead-in .. lead-out
    times = [0.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 8.0]
    refs = [
        ms.Waypoint(time=t, position=np.array(c))
        for t, c in zip(times, corners, strict=False)
    ]
    polys = ms.generate_trajectory(
        refs,
        degree=8,
        idx_minimized_orders=(4,),
        num_continuous_orders=3,
        algorithm="closed-form",
    )
    ts = np.arange(0.0, times[-1] + dt / 2, dt)
    pva = ms.compute_trajectory_derivatives(polys, ts, 3)  # (3, T, 3): pos, vel, acc
    return ts, pva[0], pva[1], pva[2]


def saddle(
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Min-snap CLOSED 3D "saddle" circuit -- two Split-S loops on a figure-8 footprint.

    A racing lap: two Split-S descending half-loops (x-z) at the ends, joined by two
    climbing, y-crossing diagonals (a figure-8 footprint). Tied into a CLOSED loop --
    the first and last waypoint coincide with a matched tangent velocity, so the seam is
    C-continuous (0 gap). Returns (ts, pos, vel, acc) -- each (T, 3) numpy in ENU; the
    drone spawns MOVING at vel[0]. Peaks ~28 deg tilt, so fly it with the PDController's
    tilt limit OFF (`tilt_limit=False`).
    """
    r, h, w, ll = 1.5, 4.0, 1.2, 3.0
    hb = h - 2 * r  # bottom altitude
    wps = [
        (-ll, -w, h),  # 0 start (+x, upper straight, y=-w) -- knot tied here
        (ll, -w, h),  # 1 upper straight end -> Split-S #1
        (ll + r, -w, h - r),  # 2 Split-S #1 apex (+x bulge)
        (ll, -w, hb),  # 3 Split-S #1 bottom (now -x, low)
        (0.0, -0.3, (h + hb) / 2),  # 4 climbing diagonal, crossing (y: -w -> +w)
        (-ll, w, h),  # 5 arrive upper (y=+w) -> Split-S #2
        (-ll - r, w, h - r),  # 6 Split-S #2 apex (-x bulge)
        (-ll, w, hb),  # 7 Split-S #2 bottom (now +x, low)
        (0.0, 0.3, (h + hb) / 2),  # 8 climbing diagonal back (y: +w -> -w)
        (-ll, -w, h),  # 9 close the knot (= wp0)
    ]
    times = [0.0, 2.5, 3.75, 5.0, 7.5, 10.0, 11.25, 12.5, 15.0, 17.5]
    v0 = np.array([2.4, 0.0, 0.0])  # tie the knot: matched tangent velocity at the ends
    refs = [
        ms.Waypoint(
            time=t,
            position=np.array(p),
            **({"velocity": v0} if i in {0, len(wps) - 1} else {}),
        )
        for i, (t, p) in enumerate(zip(times, wps, strict=True))
    ]
    polys = ms.generate_trajectory(
        refs,
        degree=8,
        idx_minimized_orders=(3, 4),
        num_continuous_orders=4,
        algorithm="closed-form",
    )
    ts = np.arange(0.0, times[-1] + dt / 2, dt)
    pva = ms.compute_trajectory_derivatives(polys, ts, 3)  # (3, T, 3): pos, vel, acc
    # Pass vehicle_mass = 1.0 kg, such that the thrust reference (discarded for now) is
    # thrust-per-unit-mass (N/kg), and we extract the useful body rates (rad/s) from the
    # quadrotor reference.
    quad_refs = ms.compute_quadrotor_trajectory(polys, ts, 1.0)
    return ts, pva[0], pva[1], pva[2], np.array(quad_refs.body_rates)
