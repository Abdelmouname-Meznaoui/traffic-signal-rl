"""Tiny end-to-end SUMO smoke test (the fast CI sample)."""
from __future__ import annotations

from pathlib import Path

import pytest

from src.scenarios import APPROACHES, build_routes

ROOT = Path(__file__).resolve().parents[1]

SUMO_ERROR: str | None = None
try:
    from src.sumo_setup import configure_sumo

    configure_sumo()
    import sumo_rl  # noqa: F401
except Exception as exc:  # pragma: no cover - depends on local install
    SUMO_ERROR = str(exc)


@pytest.mark.skipif(SUMO_ERROR is not None, reason=f"SUMO unavailable: {SUMO_ERROR}")
def test_tiny_fixed_time_episode(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    from src.envs import make_env
    from src.metrics import episode_metrics, parse_tripinfo
    from src.rollout import run_episode
    from src.policies import fixed_time_policy

    seconds = 180
    demand = {a: 300.0 for a in APPROACHES}
    split = {"left": 0.2, "straight": 0.6, "right": 0.2}
    route = tmp_path / "tiny.rou.xml"
    route.write_text(build_routes(demand, seconds, split), encoding="utf-8")
    trips = tmp_path / "trips.xml"

    cfg = {
        "episode_seconds": seconds,
        "delta_time": 5,
        "yellow_time": 2,
        "min_green": 5,
        "sumo": {"net_file": "assets/single-intersection.net.xml"},
        "reward_fn": "diff-waiting-time",
    }
    env = make_env(
        cfg,
        route_file=route,
        seed=7,
        tripinfo_path=trips,
        fixed_ts=True,
    )
    out = run_episode(env, fixed_time_policy)

    assert 30 <= out["steps"] <= 40
    assert trips.exists()
    frame = parse_tripinfo(trips)
    assert len(frame) > 0
    metrics = episode_metrics(frame, out["final_info"], out["stopped"])
    assert metrics["completed"] > 0
    assert metrics["avg_travel_time"] > 0
