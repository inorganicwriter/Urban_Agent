"""The weather-only event registry (``grid_events.json``): reading it as ``EventSpec`` records.

Screening events from rainfall and writing the registry is a build step (:mod:`urban_resilience.grid.targets`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

from urban_resilience.config import ProjectPaths
from urban_resilience.core.events import EventSpec, spec_from_dict

EVENT_REGISTRY = ProjectPaths.DATA_DIR / "beijing_sources" / "grid_events.json"


def load_grid_events(path: Path | str = EVENT_REGISTRY, eligible_only: bool = True) -> List[EventSpec]:
    """Events of the weather-only registry (eligible ones by default) as ``EventSpec``.

    A registry that lists an event id twice is refused: every step keys events by id, so a duplicate would be
    processed (and counted) twice or silently replaced."""
    records = json.loads(Path(path).read_text(encoding="utf-8"))["events"]
    ids = [r["event_id"] for r in records]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"{path} lists these event ids more than once: {duplicates}")
    return [spec_from_dict(r) for r in records if r["flags"]["eligible"] or not eligible_only]
