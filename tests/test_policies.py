"""Tests for the max-pressure baseline using a fake TraCI environment."""
from __future__ import annotations

from types import SimpleNamespace

from src.policies import MaxPressurePolicy, fixed_time_policy


class FakeLane:
    def __init__(self, counts):
        self.counts = counts

    def getLastStepVehicleNumber(self, lane_id):
        return self.counts.get(lane_id, 0)


class FakeTrafficLight:
    def getControlledLinks(self, _ts_id):
        return [
            [("n_t", "t_s", ":t_0")],
            [("e_t", "t_w", ":t_1"), ("e_t", "t_n", ":t_2")],
        ]


class FakeSumo:
    def __init__(self, counts):
        self.lane = FakeLane(counts)
        self.trafficlight = FakeTrafficLight()


class FakeEnv:
    def __init__(self, counts, current=0):
        self.ts_ids = ["t"]
        ts = SimpleNamespace(
            id="t",
            green_phase=current,
            green_phases=[
                SimpleNamespace(state="Gr"),
                SimpleNamespace(state="rG"),
            ],
        )
        self.traffic_signals = {"t": ts}
        self.sumo = FakeSumo(counts)


def test_picks_highest_pressure_phase():
    env = FakeEnv({"n_t": 10, "t_s": 2, "e_t": 3})
    assert MaxPressurePolicy().act(env) == 0


def test_downstream_blocking_reduces_pressure():
    env = FakeEnv({"n_t": 0, "t_s": 4, "e_t": 5})
    assert MaxPressurePolicy().act(env) == 1


def test_ties_keep_current_phase():
    env = FakeEnv({"n_t": 5, "e_t": 5}, current=1)
    assert MaxPressurePolicy().act(env) == 1
    env = FakeEnv({"n_t": 5, "e_t": 5}, current=0)
    assert MaxPressurePolicy().act(env) == 0


def test_policy_is_callable_like_a_rollout_policy():
    env = FakeEnv({"n_t": 1, "e_t": 2})
    assert MaxPressurePolicy()(None, env) == 1
    assert fixed_time_policy(None, env) == 0
