"""Parse SUMO tripinfo output and compute episode-level metrics."""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import pandas as pd

TRIP_FIELDS = (
    "duration",
    "waitingTime",
    "timeLoss",
    "departDelay",
    "routeLength",
)


def parse_tripinfo(path: str | Path) -> pd.DataFrame:
    """Read a SUMO tripinfo XML file into a DataFrame (one row per trip)."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=["id", *TRIP_FIELDS])
    tree = ET.parse(path)
    records: list[dict[str, Any]] = []
    for trip in tree.getroot().findall("tripinfo"):
        record: dict[str, Any] = {"id": trip.attrib.get("id", "")}
        for field in TRIP_FIELDS:
            value = trip.attrib.get(field)
            record[field] = float(value) if value is not None else np.nan
        records.append(record)
    return pd.DataFrame(records, columns=["id", *TRIP_FIELDS])


def _safe_mean(values: Iterable[float]) -> float:
    arr = np.asarray(list(values), dtype=float)
    return float(arr.mean()) if arr.size else float("nan")


def episode_metrics(
    trips: pd.DataFrame,
    final_info: dict[str, Any],
    stopped_per_step: Iterable[float],
    expected_departed: float | None = None,
) -> dict[str, float]:
    """Summarise one episode.

    Travel/waiting/time-loss means are over *completed* trips only.
    ``completion_rate`` is completed / departed vehicles, so vehicles still
    in the network at the episode end are visible instead of silently
    dropped. ``avg_stopped`` is the mean over decision steps of SUMO's
    running vehicles with speed < 0.1 m/s.
    """
    completed = int(len(trips))
    departed = float(final_info.get("system_total_departed", 0) or 0)
    teleported = float(final_info.get("system_total_teleported", 0) or 0)
    if departed <= 0:
        # Fallback: completed trips + vehicles still running at episode end.
        running = float(final_info.get("system_total_running", 0) or 0)
        departed = completed + running
    if departed <= 0 and expected_departed is not None:
        departed = float(expected_departed)
    return {
        "completed": float(completed),
        "departed": departed,
        "completion_rate": completed / departed if departed > 0 else float("nan"),
        "avg_travel_time": (
            float(trips["duration"].mean()) if completed else float("nan")
        ),
        "avg_waiting_time": (
            float(trips["waitingTime"].mean()) if completed else float("nan")
        ),
        "avg_time_loss": (
            float(trips["timeLoss"].mean()) if completed else float("nan")
        ),
        "avg_stopped": _safe_mean(stopped_per_step),
        "teleported": teleported,
    }
