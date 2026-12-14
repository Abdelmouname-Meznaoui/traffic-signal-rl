"""Render results/summary.csv into the README results block.

Usage:
    python scripts/render_results.py --summary results/summary.csv --readme README.md
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

START = "<!-- RESULTS:START -->"
END = "<!-- RESULTS:END -->"
SCENARIOS = ["unseen_high", "unseen_asym_ew", "unseen_asym_ns", "unseen_low"]
METHODS = ["fixed_time", "max_pressure", "dqn", "ppo"]
LABELS = {
    "fixed_time": "Fixed-time",
    "max_pressure": "Max-pressure",
    "dqn": "DQN",
    "ppo": "PPO",
}


def fmt(mean: float, std: float, digits: int = 1) -> str:
    if pd.isna(mean):
        return "n/a"
    if pd.isna(std) or std == 0.0:
        return f"{mean:.{digits}f}"
    return f"{mean:.{digits}f} ± {std:.{digits}f}"


def render(summary: pd.DataFrame) -> str:
    lines: list[str] = []
    for scenario in SCENARIOS:
        sub = summary[summary["scenario"] == scenario].set_index("method")
        if sub.empty:
            continue
        title = scenario.replace("_", " ").title()
        lines.append(f"### {title}")
        lines.append("")
        lines.append("| Method | Avg travel time (s) ↓ | Avg waiting (s) ↓ | Avg stopped ↓ | Completion ↑ |")
        lines.append("|---|---:|---:|---:|---:|")
        for method in METHODS:
            if method not in sub.index:
                continue
            row = sub.loc[method]
            lines.append(
                f"| {LABELS.get(method, method)} | "
                f"{fmt(row['avg_travel_time_mean'], row['avg_travel_time_std'])} | "
                f"{fmt(row['avg_waiting_time_mean'], row['avg_waiting_time_std'])} | "
                f"{fmt(row['avg_stopped_mean'], row['avg_stopped_std'], 2)} | "
                f"{fmt(row['completion_rate_mean'], row['completion_rate_std'], 3)} |"
            )
        lines.append("")
    lines.append(
        "_Values are mean ± std over 3 training seeds (baselines: over 3 evaluation seeds). "
        "Source: `results/summary.csv`._"
    )
    lines.append("")
    lines.append("### Plots (from this run)")
    lines.append("")
    lines.append('<p align="center">')
    lines.append('  <img src="results/figures/travel_time.png" alt="Travel time by scenario" width="49%">')
    lines.append('  <img src="results/figures/stopped.png" alt="Stopped vehicles by scenario" width="49%">')
    lines.append("</p>")
    lines.append('<p align="center">')
    lines.append('  <img src="results/figures/training_curves.png" alt="Training curves" width="720">')
    lines.append("</p>")
    return "\n".join(lines).strip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default="results/summary.csv")
    parser.add_argument("--readme", default="README.md")
    args = parser.parse_args()

    summary = pd.read_csv(args.summary)
    block = render(summary)
    readme = Path(args.readme)
    text = readme.read_text(encoding="utf-8")
    if START not in text or END not in text:
        raise SystemExit(f"README missing {START} / {END} markers")
    before, rest = text.split(START, 1)
    _, after = rest.split(END, 1)
    readme.write_text(before + START + "\n" + block + END + after, encoding="utf-8")
    print(f"updated {readme}")


if __name__ == "__main__":
    main()
