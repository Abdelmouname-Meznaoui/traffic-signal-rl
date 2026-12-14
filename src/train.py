"""Train DQN and PPO policies with Stable-Baselines3 on SUMO-RL.

Usage:
    python -m src.train --config configs/experiment.yaml
"""
from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from src.config import ROOT, load_config


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_model(algo: str, env, seed: int, cfg: dict[str, Any]):
    from stable_baselines3 import DQN, PPO

    params = dict(cfg["train"][algo])
    policy_kwargs = params.pop("policy_kwargs", None)
    common = dict(
        policy="MlpPolicy",
        env=env,
        seed=seed,
        verbose=0,
        device="cpu",
        policy_kwargs=policy_kwargs,
    )
    if algo == "dqn":
        return DQN(**common, **params)
    if algo == "ppo":
        return PPO(**common, **params)
    raise ValueError(f"unknown algorithm: {algo}")


def train_all(cfg: dict[str, Any], root: Path = ROOT) -> pd.DataFrame:
    """Train every algorithm x seed and save weights under artifacts/."""
    os.chdir(root)
    from stable_baselines3.common.monitor import Monitor

    from src.envs import EpisodeSeedWrapper, make_env
    from src.scenarios import ensure_scenarios
    from src.sumo_setup import configure_sumo

    configure_sumo()
    import sumo_rl

    routes = ensure_scenarios(cfg, root)
    train_scenario = cfg["sumo"]["train_scenario"]
    route_file = routes[train_scenario]
    algos = list(cfg["train"]["algos"])
    seeds = [int(s) for s in cfg["train"]["seeds"]]
    total_timesteps = int(cfg["train"]["total_timesteps"])

    models_dir = root / "artifacts" / "models"
    logs_dir = root / "artifacts" / "logs"
    models_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for algo in algos:
        for seed in seeds:
            set_global_seeds(seed)
            log_path = logs_dir / f"{algo}_seed{seed}" / "monitor.csv"
            log_path.parent.mkdir(parents=True, exist_ok=True)
            if log_path.exists():
                log_path.unlink()

            env = make_env(
                cfg,
                route_file=route_file,
                seed=seed,
                sumo_warnings=False,
            )
            env = EpisodeSeedWrapper(env, base_seed=seed * 100_000 + 17)
            env = Monitor(env, filename=str(log_path))
            model = build_model(algo, env, seed, cfg)

            started = time.time()
            model.learn(total_timesteps=total_timesteps, progress_bar=False)
            wall = time.time() - started
            model_path = models_dir / f"{algo}_seed{seed}.zip"
            model.save(str(model_path))
            env.close()

            row = {
                "algo": algo,
                "seed": seed,
                "timesteps": total_timesteps,
                "wall_time_s": round(wall, 1),
                "model_path": str(model_path.relative_to(root)),
            }
            rows.append(row)
            print(
                f"[train] {algo:3s} seed={seed} steps={total_timesteps} "
                f"time={wall:.1f}s -> {row['model_path']}",
                flush=True,
            )

    results_dir = root / cfg["results_dir"]
    results_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(results_dir / "train_runs.csv", index=False)
    meta = {
        "sumo_rl": getattr(sumo_rl, "__version__", "unknown"),
        "stable_baselines3": __import__("stable_baselines3").__version__,
        "torch": torch.__version__,
        "algos": algos,
        "seeds": seeds,
        "total_timesteps": total_timesteps,
        "train_scenario": train_scenario,
    }
    with open(results_dir / "train_meta.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="path to YAML config")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    train_all(cfg)


if __name__ == "__main__":
    main()
