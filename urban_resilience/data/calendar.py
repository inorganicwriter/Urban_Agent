"""The official holiday calendar (holiday periods and adjusted workdays) as stored in ``holiday_calendar.json``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Set

import pandas as pd

from urban_resilience.config import ProjectPaths

HOLIDAY_CALENDAR = ProjectPaths.DATA_DIR / "beijing_sources" / "holiday_calendar.json"


def load_holiday_dates(path: Path | str, pad_days: int = 0) -> Set[pd.Timestamp]:
    """Dates covered by the registered official holiday periods, optionally padded on both sides."""
    periods = json.loads(Path(path).read_text(encoding="utf-8"))["periods"]
    dates: Set[pd.Timestamp] = set()
    for period in periods:
        start = pd.Timestamp(period["start"]) - pd.Timedelta(days=pad_days)
        end = pd.Timestamp(period["end"]) + pd.Timedelta(days=pad_days)
        dates.update(pd.date_range(start, end, freq="D"))
    return dates


def load_adjusted_workdays(path: Path | str) -> Set[pd.Timestamp]:
    """Weekend dates worked in exchange for holidays (调休上班日); they break hour-of-week weekend profiles."""
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    return {pd.Timestamp(item["date"]) for item in payload.get("adjusted_workdays", [])}


def load_calendar_exclusions(path: Path | str, holiday_pad_days: int = 1) -> Set[pd.Timestamp]:
    """Dates unfit for hour-of-week baselines or placebos: padded holiday periods plus adjusted workdays."""
    return load_holiday_dates(path, pad_days=holiday_pad_days) | load_adjusted_workdays(path)
