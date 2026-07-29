"""Summarize paired evaluations against explicit acceptance criteria."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("evaluations", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    for path in args.evaluations:
        data = json.loads(path.read_text())
        paired = data["paired"]
        passed = {
            "survival": data["policy"]["terminated"]["mean"] == 0.0,
            "position_mean": paired["position_rmse"]["change_percent"] <= -5.0,
            "position_wins": paired["position_rmse"]["win_rate"] >= 0.70,
            "attitude_mean": (
                paired["attitude_angle_mean_deg"]["change_percent"] <= 10.0
            ),
            "attitude_wins": (
                paired["attitude_angle_mean_deg"]["win_rate"] >= 0.50
            ),
            "cable_length": paired["cable_length_rmse"]["change_percent"] <= 10.0,
        }
        rows.append(
            {
                "name": path.parent.name,
                "pass": all(passed.values()),
                "checks": passed,
                "position_change_percent": paired["position_rmse"]["change_percent"],
                "position_win_rate": paired["position_rmse"]["win_rate"],
                "attitude_change_percent": paired["attitude_angle_mean_deg"][
                    "change_percent"
                ],
                "attitude_win_rate": paired["attitude_angle_mean_deg"]["win_rate"],
                "cable_change_percent": paired["cable_length_rmse"]["change_percent"],
            }
        )

    lines = [
        "# Safe residual PPO 50-second evaluation",
        "",
        "| Run | Verdict | Position change | Position wins | Attitude change | Attitude wins | Cable change |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['name']} | {'PASS' if row['pass'] else 'FAIL'} "
            f"| {row['position_change_percent']:+.1f}% "
            f"| {100.0 * row['position_win_rate']:.1f}% "
            f"| {row['attitude_change_percent']:+.1f}% "
            f"| {100.0 * row['attitude_win_rate']:.1f}% "
            f"| {row['cable_change_percent']:+.1f}% |"
        )
    lines.extend(
        [
            "",
            "A checkpoint is acceptable only when every predefined check passes.",
        ]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("\n".join(lines) + "\n")
    args.output.with_suffix(".json").write_text(json.dumps(rows, indent=2) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
