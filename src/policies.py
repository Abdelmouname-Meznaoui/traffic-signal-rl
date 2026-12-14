"""Baseline signal-control policies that do not require RL libraries."""
from __future__ import annotations

import numpy as np


class MaxPressurePolicy:
    """Pick the green phase with the largest upstream-minus-downstream count.

    At every decision point (each ``delta_time`` seconds) the pressure of a
    candidate green phase is

        sum(vehicles on incoming lanes served by the phase)
        - sum(vehicles on the outgoing lanes those movements enter)

    Ties keep the current phase to avoid needless switching. The policy reads
    live lane counts through the environment's TraCI connection.
    """

    name = "max_pressure"

    def act(self, env) -> int:
        ts = env.traffic_signals[env.ts_ids[0]]
        links = env.sumo.trafficlight.getControlledLinks(ts.id)
        current = int(ts.green_phase)
        best_score: tuple[float, int] | None = None
        best_action = current

        for action, phase in enumerate(ts.green_phases):
            state = phase.state
            incoming: set[str] = set()
            outgoing: set[str] = set()
            for idx, char in enumerate(state):
                if char not in ("G", "g") or idx >= len(links):
                    continue
                for connection in links[idx]:
                    if connection:
                        incoming.add(connection[0])
                        outgoing.add(connection[1])
            if not incoming:
                continue
            pressure = sum(
                env.sumo.lane.getLastStepVehicleNumber(lane) for lane in incoming
            ) - sum(
                env.sumo.lane.getLastStepVehicleNumber(lane) for lane in outgoing
            )
            score = (float(pressure), 1 if action == current else 0)
            if best_score is None or score > best_score:
                best_score = score
                best_action = action
        return best_action

    def __call__(self, obs, env) -> int:
        return self.act(env)


def fixed_time_policy(obs, env) -> int:
    """Placeholder action for the env's built-in static-time programme."""
    return 0


def model_policy(model):
    """Wrap an SB3 model as a deterministic policy function."""

    def act(obs, env) -> int:
        action, _ = model.predict(obs, deterministic=True)
        return int(np.asarray(action).reshape(-1)[0])

    return act
