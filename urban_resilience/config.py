"""Project filesystem paths."""

from __future__ import annotations

from pathlib import Path


class ProjectPaths:
    """Project filesystem paths (``outputs/`` is git-ignored)."""

    ROOT_DIR: Path = Path(__file__).resolve().parent.parent
    DATA_DIR: Path = ROOT_DIR / "data"
    OUTPUTS_DIR: Path = ROOT_DIR / "outputs"
