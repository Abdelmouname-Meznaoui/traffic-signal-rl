"""Tests for tripinfo parsing and episode metrics."""
from __future__ import annotations

import math

import pytest

from src.metrics import episode_metrics, parse_tripinfo

TRIPINFO = """<?xml version="1.0" encoding="UTF-8"?>
<tripinfos>
  <tripinfo id="v0" duration="100.0" waitingTime="20.0" timeLoss="30.0"
            departDelay="1.0" routeLength="500.0"/>
  <tripinfo id="v1" duration="200.0" waitingTime="60.0" timeLoss="80.0"
            departDelay="2.0" routeLength="600.0"/>
</tripinfos>
"""


def test_parse_tripinfo(tmp_path):
    path = tmp_path / "trips.xml"
    path.write_text(TRIPINFO, encoding="utf-8")
    trips = parse_tripinfo(path)
    assert len(trips) == 2
    assert trips["duration"].tolist() == [100.0, 200.0]
    assert trips["id"].tolist() == ["v0", "v1"]


def test_missing_file_is_empty(tmp_path):
    trips = parse_tripinfo(tmp_path / "missing.xml")
    assert trips.empty


def test_episode_metrics(tmp_path):
    path = tmp_path / "trips.xml"
    path.write_text(TRIPINFO, encoding="utf-8")
    trips = parse_tripinfo(path)
    metrics = episode_metrics(
        trips,
        {"system_total_departed": 4, "system_total_teleported": 1},
        [0, 2, 4, 6],
    )
    assert metrics["completed"] == 2
    assert metrics["completion_rate"] == pytest.approx(0.5)
    assert metrics["avg_travel_time"] == pytest.approx(150.0)
    assert metrics["avg_waiting_time"] == pytest.approx(40.0)
    assert metrics["avg_time_loss"] == pytest.approx(55.0)
    assert metrics["avg_stopped"] == pytest.approx(3.0)
    assert metrics["teleported"] == 1


def test_no_trips_gives_nan_means():
    metrics = episode_metrics(
        parse_tripinfo("/nonexistent/trips.xml"), {"system_total_departed": 0}, [1, 2]
    )
    assert metrics["completed"] == 0
    assert math.isnan(metrics["avg_travel_time"])
    assert metrics["avg_stopped"] == pytest.approx(1.5)
