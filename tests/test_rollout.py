"""Tests for the deterministic episode-seed wrapper and rollout loop."""
from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from src.envs import EpisodeSeedWrapper
from src.rollout import run_episode


class FakeEnv(gym.Env):
    """Minimal env: 3 steps per episode, action = obs."""

    metadata = {}

    def __init__(self):
        super().__init__()
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(0.0, 1.0, shape=(2,), dtype=np.float32)
        self.seeds: list[int | None] = []
        self.closed = False
        self.steps = 0

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.seeds.append(seed)
        self.steps = 0
        return np.zeros(2, dtype=np.float32), {"system_total_departed": 3}

    def step(self, action):
        self.steps += 1
        obs = np.full(2, float(action), dtype=np.float32)
        reward = float(action)
        terminated = self.steps >= 3
        info = {
            "system_total_stopped": float(self.steps),
            "system_total_departed": 3,
        }
        return obs, reward, terminated, False, info

    def close(self):
        self.closed = True


def test_wrapper_increments_seed_each_episode():
    env = EpisodeSeedWrapper(FakeEnv(), base_seed=1000)
    env.reset()
    env.reset()
    env.reset()
    assert env.env.seeds == [1000, 1001, 1002]


def test_wrapper_honours_explicit_seed():
    env = EpisodeSeedWrapper(FakeEnv(), base_seed=1000)
    env.reset(seed=42)
    env.reset()
    assert env.env.seeds == [42, 1001]


def test_rollout_accumulates_reward_and_closes_env():
    env = FakeEnv()
    out = run_episode(env, lambda obs, e: 2)
    assert out["steps"] == 3
    assert out["total_reward"] == pytest.approx(6.0)
    assert out["stopped"] == [1.0, 2.0, 3.0]
    assert out["final_info"]["system_total_departed"] == 3
    assert env.closed
