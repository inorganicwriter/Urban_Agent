"""Weather-only screening of rain events for grid-level analysis.

Events are chosen from precipitation alone (never from mobility outcomes):

* a wet day has a lattice-point daily total >= ``point_daily_mm`` or a city-mean daily total >= ``city_daily_mm``;
* the shock period runs from the first to the last hour of that day (and contiguous wet days) whose
  city-mean hourly precipitation is >= ``hourly_mm``;
* flags record holiday adjacency, overlap with registry-excluded intervals, and how many clean weeks surround the
  event for its label baseline. Flags inform eligibility; they are recorded, never silently applied.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Set

import pandas as pd

from urban_resilience.grid.response import EventSpec

DEFAULT_RULE = {"point_daily_mm": 25.0, "city_daily_mm": 10.0, "hourly_mm": 0.3, "min_shock_hours": 3}


def _local(value, tz) -> pd.Timestamp:
    value = pd.Timestamp(value)
    return value.tz_localize(tz) if value.tzinfo is None else value.tz_convert(tz)


def wet_dates(city_daily: pd.DataFrame, city_mm: float = 5.0, point_mm: float = 10.0) -> Set[pd.Timestamp]:
    """Days wet enough to keep out of label baselines and placebo windows."""
    mask = (city_daily["city_mean_mm"] >= city_mm) | (city_daily["max_point_mm"] >= point_mm)
    return set(pd.DatetimeIndex(city_daily.index[mask]).tz_localize(None).normalize())


def screen_rain_events(
    city_hourly: pd.Series,
    point_daily_max: pd.Series,
    start: Optional[pd.Timestamp] = None,
    end: Optional[pd.Timestamp] = None,
    rule: Optional[Dict[str, float]] = None,
    horizon_hours: int = 48,
) -> List[EventSpec]:
    """Rain events from a city-mean hourly series and a daily maximum-point series (both tz-aware, local)."""
    rule = dict(DEFAULT_RULE, **(rule or {}))
    hourly = city_hourly.copy()
    if start is not None:
        hourly = hourly[hourly.index >= _local(start, hourly.index.tz)]
    if end is not None:
        hourly = hourly[hourly.index < _local(end, hourly.index.tz)]
    city_daily = hourly.resample("D").sum(min_count=1)
    point = point_daily_max.reindex(city_daily.index)
    wet = city_daily.index[(point >= rule["point_daily_mm"]) | (city_daily >= rule["city_daily_mm"])]
    if not len(wet):
        return []
    # group contiguous wet days
    groups: List[List[pd.Timestamp]] = [[wet[0]]]
    for day in wet[1:]:
        (groups[-1].append(day) if day - groups[-1][-1] == pd.Timedelta(days=1) else groups.append([day]))
    events = []
    for days in groups:
        span = hourly[(hourly.index >= days[0]) & (hourly.index < days[-1] + pd.Timedelta(days=1))]
        rainy = span.index[span >= rule["hourly_mm"]]
        if len(rainy) == 0:
            continue
        onset, last = rainy[0], rainy[-1]
        # extend across midnight while rain continues, so a storm is not cut at day boundaries
        step = pd.Timedelta(hours=1)
        while onset - step in hourly.index and hourly.loc[onset - step] >= rule["hourly_mm"]:
            onset -= step
        while last + step in hourly.index and hourly.loc[last + step] >= rule["hourly_mm"]:
            last += step
        shock_end = last + step
        if (shock_end - onset) / pd.Timedelta(hours=1) < rule["min_shock_hours"]:
            continue
        stats = {
            "city_daily_mm": [round(float(city_daily.loc[d]), 1) for d in days],
            "max_point_daily_mm": [round(float(point.loc[d]), 1) for d in days],
            "peak_city_hourly_mm": round(float(span.max()), 2),
            "rule": rule,
        }
        event_id = f"BJGRID_{onset:%Y%m%d}_RAIN"
        events.append(EventSpec(event_id, onset, shock_end, "rainstorm", horizon_hours=horizon_hours, notes=stats))
    return events


def eligibility_flags(
    spec: EventSpec,
    valid_hour: pd.Series,
    holiday_dates: Iterable[pd.Timestamp],
    excluded_intervals: Iterable[Dict[str, Any]],
    blocked_dates: Iterable[pd.Timestamp] = (),
    min_clean_weeks: int = 3,
) -> Dict[str, Any]:
    """Records whether an event window is usable and how much clean baseline it has.

    ``valid_hour`` is the panel's hourly validity (registry gate and exclusions already applied).
    ``blocked_dates`` are dates that cannot serve as baseline (holidays, wet days, other events).
    """
    tz = valid_hour.index.tz
    window = spec.window(tz)
    holidays = {pd.Timestamp(d).date() for d in holiday_dates}
    window_days = set(window.date)
    in_panel = window.isin(valid_hour.index)
    flags: Dict[str, Any] = {
        "window_in_panel": bool(in_panel.all()),
        "window_all_valid": bool(in_panel.all() and valid_hour.reindex(window).fillna(False).all()),
        "holiday_overlap_or_adjacent": any(
            (pd.Timestamp(day) + pd.Timedelta(days=k)).date() in holidays for day in window_days for k in (-1, 0, 1)
        ),
        "registry_excluded_overlap": [
            item["start"]
            for item in excluded_intervals
            if window[0] <= pd.Timestamp(item["end"]) and window[-1] >= pd.Timestamp(item["start"])
        ],
    }
    blocked = {pd.Timestamp(d).date() for d in blocked_dates} | holidays
    clean_weeks = 0
    for k in list(range(1, 11)) + list(range(-1, -11, -1)):
        shifted = window - pd.Timedelta(weeks=k)
        if not shifted.isin(valid_hour.index).all() or not valid_hour.reindex(shifted).fillna(False).all():
            continue
        if any(day in blocked for day in set(shifted.date)):
            continue
        clean_weeks += 1
    flags["clean_reference_weeks"] = clean_weeks
    flags["eligible"] = bool(
        flags["window_all_valid"]
        and not flags["holiday_overlap_or_adjacent"]
        and not flags["registry_excluded_overlap"]
        and clean_weeks >= min_clean_weeks
    )
    return flags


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


def wet_and_event_dates(city_daily: pd.DataFrame, events: Iterable[EventSpec]) -> Set[pd.Timestamp]:
    """Dates to keep out of every label baseline: wet days plus all event windows."""
    dates = wet_dates(city_daily)
    for spec in events:
        for day in spec.window(spec.onset.tz).date:
            dates.add(pd.Timestamp(day))
    return dates


__all__ = [
    "DEFAULT_RULE",
    "eligibility_flags",
    "screen_rain_events",
    "spec_from_dict",
    "spec_to_dict",
    "wet_and_event_dates",
    "wet_dates",
]
