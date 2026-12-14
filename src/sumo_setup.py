"""Locate the pip-installed SUMO binaries/tools and set SUMO_HOME early.

sumo-rl raises at import time if SUMO_HOME is not set, so this module must be
imported and ``configure_sumo()`` called before ``import sumo_rl``.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


def _candidate_homes() -> list[Path]:
    candidates: list[Path] = []
    try:
        import sumo  # type: ignore

        candidates.append(Path(sumo.__file__).resolve().parent)
    except Exception:
        pass
    binary = shutil.which("sumo")
    if binary:
        candidates.append(Path(binary).resolve().parent.parent)
    candidates.extend(
        [
            Path("/usr/share/sumo"),
            Path("/opt/homebrew/share/sumo"),
            Path("/usr/local/share/sumo"),
        ]
    )
    return candidates


def configure_sumo() -> Path:
    """Set SUMO_HOME, PATH and PYTHONPATH; return the SUMO home directory."""
    home = Path(os.environ["SUMO_HOME"]).expanduser() if "SUMO_HOME" in os.environ else None
    if home is None:
        for candidate in _candidate_homes():
            if (candidate / "bin").is_dir() or (candidate / "tools").is_dir():
                home = candidate
                break
    if home is None:
        raise RuntimeError(
            "SUMO not found. Install it with `pip install eclipse-sumo` or set "
            "SUMO_HOME to a SUMO installation."
        )
    os.environ["SUMO_HOME"] = str(home)

    bin_dir = home / "bin"
    if bin_dir.is_dir():
        os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ.get('PATH', '')}"
        if shutil.which("sumo") is None:
            raise RuntimeError(f"no sumo executable found under {bin_dir}")

    tools = home / "tools"
    if tools.is_dir() and str(tools) not in sys.path:
        sys.path.append(str(tools))
    return home
