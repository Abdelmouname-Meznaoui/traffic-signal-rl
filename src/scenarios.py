"""Deterministic synthetic demand scenarios for the 4-way intersection.

The network is sumo-rl's 2-way single intersection: one incoming lane per
approach, all movements allowed. A scenario is a set of hourly approach
volumes plus a fixed left/straight/right split.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

APPROACHES = ("n", "e", "s", "w")
TURNS = ("left", "straight", "right")

# Incoming edge -> outgoing edge for every movement.
MOVES: dict[str, dict[str, str]] = {
    "n": {"left": "n_t t_e", "straight": "n_t t_s", "right": "n_t t_w"},
    "e": {"left": "e_t t_s", "straight": "e_t t_w", "right": "e_t t_n"},
    "s": {"left": "s_t t_w", "straight": "s_t t_n", "right": "s_t t_e"},
    "w": {"left": "w_t t_n", "straight": "w_t t_e", "right": "w_t t_s"},
}


def build_routes(
    demand: dict[str, float],
    seconds: int,
    turn_split: dict[str, float],
) -> str:
    """Return SUMO route XML with one flow per approach/movement."""
    missing = [a for a in APPROACHES if a not in demand]
    if missing:
        raise ValueError(f"missing demand for approaches: {missing}")
    total_split = sum(turn_split[t] for t in TURNS)
    if abs(total_split - 1.0) > 1e-6:
        raise ValueError(f"turn split must sum to 1, got {total_split}")
    if any(v < 0 for v in demand.values()):
        raise ValueError("demand must be non-negative")

    lines = ['<routes>']
    for approach in APPROACHES:
        for turn in TURNS:
            route_id = f"route_{approach}_{turn}"
            lines.append(
                f'    <route id="{route_id}" edges="{MOVES[approach][turn]}"/>'
            )
    for approach in APPROACHES:
        for turn in TURNS:
            flow_id = f"flow_{approach}_{turn}"
            rate = float(demand[approach]) * float(turn_split[turn])
            lines.append(
                "    <flow "
                f'id="{flow_id}" route="route_{approach}_{turn}" '
                f'begin="0" end="{int(seconds)}" vehsPerHour="{rate:.3f}" '
                'departSpeed="max" departLane="best"/>'
            )
    lines.append("</routes>")
    return "\n".join(lines) + "\n"


def scenario_path(root: Path, scenario_dir: str, name: str) -> Path:
    return root / scenario_dir / f"{name}.rou.xml"


def ensure_scenarios(
    cfg: dict[str, Any], root: Path, names: list[str] | None = None
) -> dict[str, Path]:
    """Write route files for the requested scenarios and return their paths."""
    sumo_cfg = cfg["sumo"]
    demand_cfg = sumo_cfg["scenarios"]
    targets = names or list(demand_cfg)
    seconds = int(cfg["episode_seconds"])
    turn_split = sumo_cfg["turn_split"]
    paths: dict[str, Path] = {}
    for name in targets:
        if name not in demand_cfg:
            raise KeyError(f"unknown scenario {name!r}")
        demand = {a: float(demand_cfg[name][a]) for a in APPROACHES}
        path = scenario_path(root, sumo_cfg["scenario_dir"], name)
        path.parent.mkdir(parents=True, exist_ok=True)
        text = build_routes(demand, seconds, turn_split)
        if not path.exists() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
        paths[name] = path
    return paths


def describe_scenarios(cfg: dict[str, Any]) -> str:
    lines = [f"{'scenario':16s} {'n':>6s} {'e':>6s} {'s':>6s} {'w':>6s}"]
    for name, demand in cfg["sumo"]["scenarios"].items():
        lines.append(
            f"{name:16s} {demand['n']:6.0f} {demand['e']:6.0f} "
            f"{demand['s']:6.0f} {demand['w']:6.0f}"
        )
    return "\n".join(lines)
