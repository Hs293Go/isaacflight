# Visualization & Presentation Policy

Every example in isaacflight earns its headline figure the same way: **show the geometry the
way the reference does — then annotate the numbers the reference omits.** This page is the
policy that keeps the racing, tracking, and classical examples visually coherent, and the
contract a new example's visualization must satisfy.

!!! abstract "The one rule to remember"
    The headline artifact is an **Isaac-free, dump-driven matplotlib animation**: the sim run
    records a compact geometry `.npz`; a pure `numpy + matplotlib` script animates it. It is
    reproducible, headless, diffable, and re-styleable in seconds without booting Isaac.

## Why this shape

We benchmark against work whose shareable artifact is a *video* — e.g.
[PAMPC](https://github.com/uzh-rpg/rpg_mpc) (Falanga et al.), the seminal perception-aware MPC,
whose clips show the geometry (trajectory, camera **frustum**, landmark) but carry **no
on-frame numbers**. Matching only the clip concedes the intuition; a bare table throws it
away. The policy is the synthesis: **the reference's spatial legibility plus the
authoritative metrics, on the same frame.**

RTX first-person capture (the immersive cockpit view) is cinematic but **windowed-only**
(headless RTX render-products crash the build), non-reproducible, and carries no on-frame
numbers. So it is a demoted **beauty shot**, never the headline.

```mermaid
flowchart LR
    P["policy rollout<br/>(boots Isaac)"] -->|"--dump"| N["geometry .npz<br/>(pos · landmarks · task signal · metrics)"]
    N --> V["viz_*.py<br/>(numpy + matplotlib, NO Isaac)"]
    V --> G["headline .gif"]
```

## The record → render split

- **Record (in the rollout).** The `play`/`eval` script that already boots Isaac gains an
  opt-in `--dump path.npz`. It records, for a handful of envs (`--dump_envs`, default 6), the
  per-step **geometry** (drone positions, task landmarks, the one scalar the task optimizes)
  and the **authoritative full-batch metrics** the reporter prints. The dump is a diagnostic:
  off by default, and the reported numbers never depend on it.
- **Render (Isaac-free).** A `viz_*.py` script imports **only** `numpy` + `matplotlib`, reads
  one `.npz`, and writes the `.gif`. It never imports `isaacflight` or `isaacsim`, so the
  animation re-styles in seconds and runs anywhere.

!!! warning "Full-batch caption, small-batch picture"
    The picture features a few envs; the **caption must carry the metrics computed on the full
    eval batch** (dumped as scalars), so the headline number matches the `play`/`eval` reporter
    — never the 6-env viz sample.

## The shared visual grammar

Two examples, one grammar. Scripts **share the grammar, not a module** — each `viz_*.py` is
self-contained (the tracking one lives in a standalone consumer project; forcing a shared
import across that boundary would betray the MWE ethos). They stay symmetric by convention.

| Element | Convention |
|---|---|
| **Left panel** | The scene, in **3D** where the geometry earns it (a course flown in space, an FOV cone) — orthographic projection, **static camera** (an orbiting view changes every pixel every frame and defeats GIF delta encoding). Task landmarks (target / gate windows); the **hero** drone with a **fading trail**; sibling envs as faint **ghosts** *when they share the landmark* (the common gate course) — dropped when each env tracks its own moving target; **one event-colored element** that reads the task state. |
| **Right panel** | The **one scalar the task optimizes**, vs time, against its **constraint line** (camera→target angle vs the FOV edge; gates-passed staircase vs the horizon). |
| **Caption** | The headline metrics, **bold**, full-batch, matching the reporter. |

### Palette (shared vocabulary)

| Role | Color |
|---|---|
| hero drone / trail | `royalblue` |
| sibling ghosts | `0.75` grey |
| success / in-spec (FOV kept, next gate) | `limegreen` |
| breach / out-of-spec (FOV lost) | `darkorange` |
| landmark (tracked target) | `crimson` |
| gate window (racing) | racing-orange `#e8710a`, start gate green |

The **event-colored element** is the grammar's heart: the tracking FOV wedge turns green→amber
the instant the target leaves the cone; the racing course highlights the *next* gate the hero
is threading. It is the qualitative signal the reference shows — colocated with the number.

## The three instances

- **Tracking** — `getting-started/rl/viz_track.py`:
  left = the perception-aware orbit of a (drifting) target — the moving reference circle, the
  target + its path, the drone + trail, the FOV wedge; right = camera→target angle vs the FOV
  edge; caption = `contour · lag · FOV keep`. PAMPC's frustum clip, with the metrics on-frame.
- **Racing** — `scripts/viz_race.py`, fed by `race_eval --dump`: left = the course in
  **3D** (gate windows as vertical frames, start green / others orange, the **next** gate
  lit), the hero + trail + nose tick threading them, ghosts; right = the gates-passed
  staircase vs the batch mean; caption = `mean gates · survival · peak`. The reproducible,
  annotated counterpart to the RTX FPV clip.
- **Slung transport** — `scripts/viz_slung.py`, fed by `slung_track --dump` (classical) or
  `slung_eval --dump` (RL policy) — **one schema, either controller**: left = the payload's
  reference ring + the hero climate's drone–cable–load rig in 3D, the cable/load flipping
  green → amber past 10 cm of payload error (the event color), ghost payloads from the
  other wind conditions; right = |payload − ref| vs the 0.2 m report gate and the hero
  climate's full-batch RMS; caption = `calm RMS · hero-climate RMS · survival`. The
  classical-vs-RL scoreboard, animated.

![racing headline — viz_race.py on a real figure-8 rollout](media/race.gif)

*The GPU-parallel batch flying isaac-drone-racing's figure-8: the hero threads each window
(the next lit green), the staircase climbs to the batch mean. `mean 32.0 gates · 100%
survival · peak 32` — four full laps from every spawn, the numbers the RTX FPV clip never
shows.*

## Checklist for a new example's visualization

1. Add `--dump path.npz` + `--dump_envs N` to the rollout; record geometry **and** full-batch
   metric scalars.
2. Write `viz_<name>.py` next to the example: `numpy + matplotlib` only, reads one `.npz`.
3. Follow the grammar: the scene (3D, static ortho camera; hero + trail + ghosts + event
   color) | task-scalar-vs-constraint panel | bold full-batch caption. Reuse the palette.
4. End the render with `scripts/_gifopt.py`'s delta re-encode (the repo scripts import it;
   a standalone consumer inlines the ~30-line helper) — the static camera is what makes
   the per-rectangle diff pay, typically 2–4× smaller with no visible loss.
5. The headline `.gif` in the README is this script's output — not an RTX capture.
