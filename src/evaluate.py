"""Evaluate fixed-time, max-pressure and trained DQN/PPO on unseen demand.

Usage:
    python -m src.evaluate --config configs/experiment.yaml
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import ROOT, load_config
from src.metrics import episode_metrics, parse_tripinfo
from src.policies import MaxPressurePolicy, fixed_time_policy, model_policy
from src.rollout import run_episode

METRICS = (
    "avg_travel_time",
    "avg_waiting_time",
    "avg_time_loss",
    "avg_stopped",
    "completion_rate",
    "completed",
)


def _load_model(algo: str, path: Path):
    from stable_baselines3 import DQN, PPO

    cls = DQN if algo == "dqn" else PPO
    return cls.load(str(path), device="cpu")


def evaluate_all(cfg: dict[str, Any], root: Path = ROOT) -> tuple[pd.DataFrame, pd.DataFrame]:
    os.chdir(root)
    from src.envs import make_env
    from src.scenarios import ensure_scenarios

    algos = list(cfg["train"]["algos"])
    train_seeds = [int(s) for s in cfg["train"]["seeds"]]
    test_scenarios = list(cfg["eval"]["scenarios"])
    eval_seeds = [int(s) for s in cfg["eval"]["seeds"]]
    routes = ensure_scenarios(cfg, root, test_scenarios)

    results_dir = root / cfg["results_dir"]
    (results_dir / "figures").mkdir(parents=True, exist_ok=True)
    models_dir = root / "artifacts" / "models"
    trip_dir = root / "artifacts" / "eval_tripinfo"
    trip_dir.mkdir(parents=True, exist_ok=True)

    loaded: dict[tuple[str, int], Any] = {}
    for algo in algos:
        for seed in train_seeds:
            path = models_dir / f"{algo}_seed{seed}.zip"
            if not path.exists():
                raise FileNotFoundError(
                    f"missing model {path}. Run `python -m src.train --config "
                    f"{cfg.get('_config_path', 'configs/experiment.yaml')}` first."
                )
            loaded[(algo, seed)] = _load_model(algo, path)

    rows: list[dict[str, Any]] = []
    for scenario in test_scenarios:
        for eval_seed in eval_seeds:
            methods: list[tuple[str, int | None, str]] = [
                ("fixed_time", None, "baseline"),
                ("max_pressure", None, "baseline"),
            ]
            for algo in algos:
                for seed in train_seeds:
                    methods.append((algo, seed, "rl"))

            for method, train_seed, kind in methods:
                tag = f"{method}" + (f"_s{train_seed}" if train_seed is not None else "")
                trip_path = trip_dir / f"{scenario}_{tag}_e{eval_seed}.xml"
                env = make_env(
                    cfg,
                    route_file=routes[scenario],
                    seed=eval_seed,
                    tripinfo_path=trip_path,
                    fixed_ts=(method == "fixed_time"),
                    sumo_warnings=False,
                )
                if method == "fixed_time":
                    policy = fixed_time_policy
                elif method == "max_pressure":
                    policy = MaxPressurePolicy()
                else:
                    policy = model_policy(loaded[(method, int(train_seed))])

                out = run_episode(env, policy)
                trips = parse_tripinfo(trip_path)
                demand = cfg["sumo"]["scenarios"][scenario]
                expected = sum(float(demand[k]) for k in ("n","e","s","w")) * (int(cfg["episode_seconds"]) / 3600.0)
                metrics = episode_metrics(
                    trips, out["final_info"], out["stopped"], expected_departed=expected
                )
                row = {
                    "scenario": scenario,
                    "method": method,
                    "kind": kind,
                    "train_seed": train_seed if train_seed is not None else -1,
                    "eval_seed": eval_seed,
                    "steps": out["steps"],
                    **metrics,
                }
                rows.append(row)
                print(
                    f"[eval] {scenario:12s} {tag:14s} e{eval_seed} "
                    f"travel={metrics['avg_travel_time']:7.1f}s "
                    f"wait={metrics['avg_waiting_time']:6.1f}s "
                    f"done={metrics['completion_rate']:.3f}",
                    flush=True,
                )
                if trip_path.exists():
                    trip_path.unlink()

    raw = pd.DataFrame(rows)
    raw.to_csv(results_dir / "eval_runs.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    for scenario in test_scenarios:
        for method in ["fixed_time", "max_pressure", *algos]:
            sub = raw[(raw["scenario"] == scenario) & (raw["method"] == method)]
            if sub.empty:
                continue
            if method in algos:
                # Average eval seeds within each training seed, then report
                # mean/std over training seeds.
                per_train = sub.groupby("train_seed")[list(METRICS)].mean()
                mean = per_train.mean()
                std = per_train.std(ddof=1)
                n_train, n_eval = len(per_train), sub["eval_seed"].nunique()
            else:
                mean = sub[list(METRICS)].mean()
                std = sub[list(METRICS)].std(ddof=1)
                n_train, n_eval = 1, sub["eval_seed"].nunique()
            record: dict[str, Any] = {
                "scenario": scenario,
                "method": method,
                "n_train_seeds": n_train,
                "n_eval_seeds": n_eval,
                "n_runs": len(sub),
            }
            for metric in METRICS:
                record[f"{metric}_mean"] = float(mean[metric])
                record[f"{metric}_std"] = (
                    float(std[metric]) if pd.notna(std[metric]) else 0.0
                )
            summary_rows.append(record)
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(results_dir / "summary.csv", index=False)

    payload = {
        "config": {
            "train_scenario": cfg["sumo"]["train_scenario"],
            "test_scenarios": test_scenarios,
            "eval_seeds": eval_seeds,
            "train_seeds": train_seeds,
            "episode_seconds": cfg["episode_seconds"],
            "delta_time": cfg["delta_time"],
            "reward_fn": cfg.get("reward_fn", "diff-waiting-time"),
        },
        "summary": summary.to_dict(orient="records"),
        "raw": raw.to_dict(orient="records"),
    }
    with open(results_dir / "summary.json", "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=2, default=str)

    _plot_summary(summary, test_scenarios, results_dir, "avg_travel_time", "Average travel time (s)", "travel_time")
    _plot_summary(summary, test_scenarios, results_dir, "avg_stopped", "Mean stopped vehicles", "stopped")
    _plot_training_curves(root, results_dir)
    _print_summary(summary)
    return summary, raw


def _plot_summary(
    summary: pd.DataFrame,
    scenarios: list[str],
    results_dir: Path,
    metric: str,
    ylabel: str,
    filename: str,
) -> None:
    methods = ["fixed_time", "max_pressure"]
    for method in summary["method"].unique():
        if method not in methods:
            methods.append(method)
    colors = {
        "fixed_time": "#8da0cb",
        "max_pressure": "#66c2a5",
        "dqn": "#fc8d62",
        "ppo": "#e78ac3",
    }
    ncols = 2
    nrows = int(np.ceil(len(scenarios) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(11, 3.6 * nrows), squeeze=False)
    for ax, scenario in zip(axes.flat, scenarios):
        sub = summary[summary["scenario"] == scenario].set_index("method")
        vals = [sub.loc[m, f"{metric}_mean"] if m in sub.index else np.nan for m in methods]
        errs = [sub.loc[m, f"{metric}_std"] if m in sub.index else np.nan for m in methods]
        x = np.arange(len(methods))
        ax.bar(
            x,
            vals,
            yerr=errs,
            capsize=3,
            color=[colors.get(m, "#999999") for m in methods],
        )
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in methods], fontsize=8)
        ax.set_title(scenario)
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", alpha=0.25)
    for ax in axes.flat[len(scenarios):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(results_dir / "figures" / f"{filename}.png", dpi=150)
    plt.close(fig)


def _plot_training_curves(root: Path, results_dir: Path) -> None:
    logs = sorted((root / "artifacts" / "logs").glob("*_seed*/monitor.csv"))
    if not logs:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for path in logs:
        try:
            frame = pd.read_csv(path, skiprows=1)
        except Exception:
            continue
        if "r" not in frame.columns or frame.empty:
            continue
        label = path.parent.name
        smoothed = frame["r"].rolling(min(20, len(frame)), min_periods=1).mean()
        ax.plot(smoothed, linewidth=1.1, label=label)
    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode reward (rolling mean)")
    ax.set_title("Training curves")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(results_dir / "figures" / "training_curves.png", dpi=150)
    plt.close(fig)


def _print_summary(summary: pd.DataFrame) -> None:
    print("\nMean over evaluation seeds (RL: mean over training seeds):")
    header = f"{'scenario':14s} {'method':13s} {'travel':>8s} {'wait':>7s} {'stopped':>8s} {'completion':>10s}"
    print(header)
    print("-" * len(header))
    for _, row in summary.iterrows():
        print(
            f"{row['scenario']:14s} {row['method']:13s} "
            f"{row['avg_travel_time_mean']:8.1f} "
            f"{row['avg_waiting_time_mean']:7.1f} "
            f"{row['avg_stopped_mean']:8.2f} "
            f"{row['completion_rate_mean']:10.3f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="path to YAML config")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    cfg["_config_path"] = args.config
    (ROOT / cfg["results_dir"] / "figures").mkdir(parents=True, exist_ok=True)
    evaluate_all(cfg)


if __name__ == "__main__":
    main()
