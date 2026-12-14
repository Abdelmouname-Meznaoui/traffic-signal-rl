"""Generate the deterministic SUMO route files for every configured scenario.

Usage:
    python scripts/make_scenarios.py --config configs/experiment.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import load_config  # noqa: E402
from src.scenarios import describe_scenarios, ensure_scenarios  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/experiment.yaml")
    args = parser.parse_args()
    cfg = load_config(ROOT / args.config)
    print(describe_scenarios(cfg))
    paths = ensure_scenarios(cfg, ROOT)
    for name, path in paths.items():
        print(f"{name:16s} -> {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
