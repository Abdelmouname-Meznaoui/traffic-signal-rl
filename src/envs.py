"""Gymnasium environment construction and per-episode SUMO seeding."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import gymnasium as gym

from src.sumo_setup import configure_sumo

configure_sumo()
import sumo_rl  # noqa: E402  (must follow configure_sumo)


class EpisodeSeedWrapper(gym.Wrapper):
    """Use a different SUMO seed on every episode, deterministically.

    sumo-rl keeps the constructor seed on reset unless one is passed. SB3 calls
    ``reset()`` without arguments, so without this wrapper every training
    episode would see identical vehicle departure randomness.
    """

    def __init__(self, env: gym.Env, base_seed: int):
        super().__init__(env)
        self.base_seed = int(base_seed)
        self.episode = 0

    def reset(self, **kwargs):
        if "seed" not in kwargs:
            kwargs["seed"] = self.base_seed + self.episode
        self.episode += 1
        return self.env.reset(**kwargs)


def make_env(
    cfg: dict[str, Any],
    route_file: Path,
    seed: int,
    tripinfo_path: Path | None = None,
    fixed_ts: bool = False,
    sumo_warnings: bool = False,
) -> sumo_rl.SumoEnvironment:
    """Build a single-agent sumo-rl environment from the experiment config."""
    root = Path.cwd()
    net_file = root / cfg["sumo"]["net_file"]
    route_file = Path(route_file)
    if not net_file.exists():
        raise FileNotFoundError(f"network file not found: {net_file}")
    if not route_file.exists():
        raise FileNotFoundError(f"route file not found: {route_file}")

    additional = ""
    if tripinfo_path is not None:
        tripinfo_path = Path(tripinfo_path)
        tripinfo_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            trip_arg = tripinfo_path.resolve().relative_to(root.resolve())
        except ValueError:
            # SUMO's additional command string is split on spaces, so paths
            # outside the repo must not contain spaces.
            if " " in str(tripinfo_path):
                raise ValueError(
                    "tripinfo path outside the repo must not contain spaces"
                )
            trip_arg = tripinfo_path.resolve()
        additional = f"--tripinfo-output {trip_arg}"

    env = sumo_rl.SumoEnvironment(
        net_file=str(net_file),
        route_file=str(route_file),
        single_agent=True,
        use_gui=False,
        num_seconds=int(cfg["episode_seconds"]),
        delta_time=int(cfg["delta_time"]),
        yellow_time=int(cfg["yellow_time"]),
        min_green=int(cfg["min_green"]),
        reward_fn=cfg.get("reward_fn", "diff-waiting-time"),
        sumo_seed=int(seed),
        sumo_warnings=sumo_warnings,
        fixed_ts=fixed_ts,
        additional_sumo_cmd=additional or None,
    )
    return env
