"""Sanity checks on the experiment configuration."""
from __future__ import annotations

import pytest

from src.config import ROOT, load_config
from src.scenarios import APPROACHES, TURNS

CFG = load_config(ROOT / "configs" / "experiment.yaml")


def test_turn_split_sums_to_one():
    split = CFG["sumo"]["turn_split"]
    assert set(split) == set(TURNS)
    assert sum(split.values()) == pytest.approx(1.0)


def test_every_scenario_defines_all_approaches():
    for name, demand in CFG["sumo"]["scenarios"].items():
        assert set(demand) == set(APPROACHES), name
        assert all(float(v) >= 0 for v in demand.values()), name


def test_train_scenario_is_not_evaluated():
    train = CFG["sumo"]["train_scenario"]
    assert train in CFG["sumo"]["scenarios"]
    assert train not in CFG["eval"]["scenarios"]


def test_network_asset_exists():
    assert (ROOT / CFG["sumo"]["net_file"]).is_file()


def test_at_least_three_training_seeds():
    assert len(CFG["train"]["seeds"]) >= 3
    assert len(set(CFG["train"]["seeds"])) == len(CFG["train"]["seeds"])
    assert set(CFG["train"]["algos"]) == {"dqn", "ppo"}
