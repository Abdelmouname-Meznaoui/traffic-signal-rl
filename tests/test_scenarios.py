"""Unit tests for deterministic demand generation."""
from __future__ import annotations

import xml.etree.ElementTree as ET

import pytest

from src.scenarios import APPROACHES, build_routes, ensure_scenarios

DEMAND = {a: 600.0 for a in APPROACHES}
SPLIT = {"left": 0.2, "straight": 0.6, "right": 0.2}


def test_build_routes_has_one_flow_per_movement():
    root = ET.fromstring(build_routes(DEMAND, seconds=3600, turn_split=SPLIT))
    flows = root.findall("flow")
    routes = root.findall("route")
    assert len(flows) == 12
    assert len(routes) == 12
    assert {f.attrib["id"] for f in flows} == {
        f"flow_{a}_{t}" for a in APPROACHES for t in SPLIT
    }


def test_flow_rates_follow_demand_and_split():
    root = ET.fromstring(build_routes(DEMAND, seconds=3600, turn_split=SPLIT))
    rates = {
        f.attrib["id"]: float(f.attrib["vehsPerHour"]) for f in root.findall("flow")
    }
    assert rates["flow_n_left"] == pytest.approx(120.0)
    assert rates["flow_n_straight"] == pytest.approx(360.0)
    assert sum(rates[f"flow_n_{t}"] for t in SPLIT) == pytest.approx(600.0)
    assert rates["flow_e_straight"] == pytest.approx(360.0)


def test_flow_time_window_matches_episode():
    root = ET.fromstring(build_routes(DEMAND, seconds=900, turn_split=SPLIT))
    assert {f.attrib["end"] for f in root.findall("flow")} == {"900"}


def test_invalid_inputs_raise():
    with pytest.raises(ValueError):
        build_routes({"n": 600, "e": 600}, 3600, SPLIT)
    with pytest.raises(ValueError):
        build_routes(DEMAND, 3600, {"left": 0.5, "straight": 0.6, "right": 0.2})
    with pytest.raises(ValueError):
        build_routes({**DEMAND, "n": -1}, 3600, SPLIT)


def test_ensure_scenarios_writes_files(tmp_path):
    cfg = {
        "episode_seconds": 600,
        "sumo": {
            "scenario_dir": "scenarios",
            "turn_split": SPLIT,
            "scenarios": {"train": {a: 600 for a in APPROACHES}},
        },
    }
    paths = ensure_scenarios(cfg, tmp_path, ["train"])
    assert paths["train"].exists()
    assert paths["train"].parent == tmp_path / "scenarios"
    text = paths["train"].read_text(encoding="utf-8")
    assert 'id="flow_w_right"' in text
