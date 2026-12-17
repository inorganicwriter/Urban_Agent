"""Event windows (``EventSpec``), their registry form, and the wet-day rules shared by every layer.

Screening events from rainfall lives in :mod:`urban_resilience.grid.events`; this module holds only what the data
layer needs to read the registry and to keep wet days and event windows out of baselines.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, Set

import pandas as pd


def _local(value, tz) -> pd.Timestamp:
    value = pd.Timestamp(value)
    return value.tz_localize(tz) if value.tzinfo is None else value.tz_convert(tz)


@dataclass(frozen=True)
class EventSpec:
    """An event (or placebo) window: onset, end of the shock, hours before and recovery horizon after."""

    event_id: str
    onset: pd.Timestamp
    shock_end: pd.Timestamp
    hazard_type: str = "rainstorm"
    pre_hours: int = 24
    horizon_hours: int = 48  # after shock_end
    notes: Dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def shock_hours(self) -> int:
        return int((self.shock_end - self.onset) / pd.Timedelta(hours=1))

    def window(self, tz) -> pd.DatetimeIndex:
        start = _local(self.onset, tz) - pd.Timedelta(hours=self.pre_hours)
        hours = self.pre_hours + self.shock_hours + self.horizon_hours
        return pd.date_range(start, periods=hours, freq="h")

    def shifted(self, delta: pd.Timedelta, suffix: str) -> "EventSpec":
        return EventSpec(
            f"{self.event_id}{suffix}",
            self.onset + delta,
            self.shock_end + delta,
            self.hazard_type,
            self.pre_hours,
            self.horizon_hours,
            {"placebo_of": self.event_id},
        )


def spec_to_dict(spec: EventSpec) -> Dict[str, Any]:
    return {
        "event_id": spec.event_id,
        "hazard_type": spec.hazard_type,
        "onset": spec.onset.isoformat(),
        "shock_end": spec.shock_end.isoformat(),
        "shock_hours": spec.shock_hours,
        "pre_hours": spec.pre_hours,
        "horizon_hours": spec.horizon_hours,
        "notes": spec.notes,
    }


def spec_from_dict(record: Dict[str, Any]) -> EventSpec:
    return EventSpec(
        record["event_id"],
        pd.Timestamp(record["onset"]),
        pd.Timestamp(record["shock_end"]),
        record.get("hazard_type", "rainstorm"),
        int(record.get("pre_hours", 24)),
        int(record.get("horizon_hours", 48)),
        dict(record.get("notes", {})),
    )


def wet_dates(city_daily: pd.DataFrame, city_mm: float = 5.0, point_mm: float = 10.0) -> Set[pd.Timestamp]:
    """Days wet enough to keep out of label baselines and placebo windows."""
    mask = (city_daily["city_mean_mm"] >= city_mm) | (city_daily["max_point_mm"] >= point_mm)
    return set(pd.DatetimeIndex(city_daily.index[mask]).tz_localize(None).normalize())


def wet_and_event_dates(city_daily: pd.DataFrame, events: Iterable[EventSpec]) -> Set[pd.Timestamp]:
    """Dates to keep out of every label baseline: wet days plus all event windows."""
    dates = wet_dates(city_daily)
    for spec in events:
        for day in spec.window(spec.onset.tz).date:
            dates.add(pd.Timestamp(day))
    return dates
