"""Summarize paired evaluations of PPO-gated disturbance compensation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

METRICS = ("position_rmse", "attitude_angle_mean_deg", "cable_length_rmse")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluations", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    disturbance_sources = set()
    for path in args.evaluations:
        data = json.loads(path.read_text())
        disturbance_sources.add(data.get("disturbance_source", "measured"))
        paired = data["paired"]
        checks = {
            "survival": data["policy"]["terminated"] == 0.0,
            **{
                f"{metric}_mean": paired[metric]["change_percent"] <= 0.0
                for metric in METRICS
            },
            **{
                f"{metric}_wins": paired[metric]["win_rate"] >= 0.50
                for metric in METRICS
            },
        }
        rows.append(
            {
                "name": path.parent.name,
                "pass": all(checks.values()),
                "checks": checks,
                "paired": paired,
            }
        )

    source_label = (
        "Causal UDE d_j estimate"
        if disturbance_sources == {"ude"}
        else "Measured d_j"
        if disturbance_sources == {"measured"}
        else "Mixed-source d_j"
    )
    lines = [
        f"# {source_label} PPO gate: 50-second paired evaluation",
        "",
        "A run passes only with zero safety terminations, non-worse mean",
        "position/attitude/cable metrics, and at least 50% paired wins for each.",
        "",
        "| Run | Verdict | Position | Pos. wins | Attitude | Att. wins "
        "| Cable | Cable wins |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        paired = row["paired"]
        lines.append(
            f"| {row['name']} | {'PASS' if row['pass'] else 'FAIL'} "
            f"| {paired['position_rmse']['change_percent']:+.1f}% "
            f"| {100.0 * paired['position_rmse']['win_rate']:.1f}% "
            f"| {paired['attitude_angle_mean_deg']['change_percent']:+.1f}% "
            f"| {100.0 * paired['attitude_angle_mean_deg']['win_rate']:.1f}% "
            f"| {paired['cable_length_rmse']['change_percent']:+.1f}% "
            f"| {100.0 * paired['cable_length_rmse']['win_rate']:.1f}% |"
        )
    lines.extend(
        [
            "",
            "The experiment is accepted only if all three independent runs pass.",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    args.output.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
