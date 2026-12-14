"""Run one controlled SUMO episode and collect statistics."""
from __future__ import annotations

from typing import Any, Callable

import numpy as np

Policy = Callable[[np.ndarray, Any], int]


def run_episode(
    env,
    policy: Policy,
    reset_seed: int | None = None,
    max_steps: int = 200_000,
) -> dict[str, Any]:
    """Step ``env`` until truncation; closes the env so tripinfo is flushed."""
    if reset_seed is None:
        obs, info = env.reset()
    else:
        obs, info = env.reset(seed=int(reset_seed))

    stopped: list[float] = []
    rewards: list[float] = []
    steps = 0
    done = False
    while not done:
        action = policy(obs, env)
        obs, reward, terminated, truncated, info = env.step(action)
        done = bool(terminated or truncated)
        stopped.append(float(info.get("system_total_stopped", 0.0)))
        rewards.append(float(reward))
        steps += 1
        if steps > max_steps:
            env.close()
            raise RuntimeError(f"episode exceeded {max_steps} decision steps")

    final_info = dict(info)
    # SUMO/sumo-rl do not expose cumulative departed in info; capture it here.
    try:
        running = int(env.sumo.vehicle.getIDCount())
        arrived = int(env.sumo.simulation.getArrivedNumber())
        # best-effort: at episode end departed ~= arrived + still-running
        # (vehicles not yet inserted are counted separately via expected_departed)
        final_info.setdefault("system_total_running", float(running))
        final_info.setdefault("system_total_arrived_step", float(arrived))
    except Exception:
        pass
    env.close()
    return {
        "final_info": final_info,
        "stopped": stopped,
        "rewards": rewards,
        "steps": steps,
        "total_reward": float(np.sum(rewards)),
    }
