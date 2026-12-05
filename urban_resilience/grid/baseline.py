"""Ex-ante expected activity per cell and separation of the city-wide common component.

* :func:`hour_of_week_baseline` builds ``B_i(how)``, the median of each cell's activity at each hour-of-week over
  a pre-event window. Only hours strictly before ``before`` are used, invalid hours and holiday dates are skipped.
* :func:`decompose_log_ratio` splits ``log((A+1)/(B+1))`` into a city-wide common factor ``c(t)`` (cross-cell
  median per hour) and the cell-specific remainder. At 500 m most day-to-day variation is common to the whole
  city, so cell heterogeneity -- the quantity a resilience map must rank -- lives in the remainder.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Iterable, Optional, Set

import numpy as np
import pandas as pd

from urban_resilience.grid.panel import GridPanel

HOURS_PER_WEEK = 168


def hour_of_week(timestamps: pd.DatetimeIndex) -> np.ndarray:
    return (timestamps.dayofweek * 24 + timestamps.hour).to_numpy()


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


@dataclass
class HourOfWeekBaseline:
    profile: np.ndarray  # (168, N) median activity
    counts: np.ndarray  # (168, N) observations behind each median
    window_start: pd.Timestamp
    window_end: pd.Timestamp  # exclusive; equals the event cut-off

    def expected(self, timestamps: pd.DatetimeIndex) -> np.ndarray:
        """Expected activity (T, N) for arbitrary timestamps; NaN where the profile is unsupported."""
        return self.profile[hour_of_week(timestamps)]


def hour_of_week_baseline(
    panel: GridPanel,
    before: pd.Timestamp,
    weeks: int = 8,
    min_obs: int = 3,
    exclude_dates: Optional[Iterable[pd.Timestamp]] = None,
) -> HourOfWeekBaseline:
    """Median activity by hour-of-week from the ``weeks`` before ``before`` (exclusive): no post-cut-off data."""
    tz = panel.timestamps.tz
    before = pd.Timestamp(before)
    before = before.tz_localize(tz) if before.tzinfo is None else before.tz_convert(tz)
    start = before - pd.Timedelta(weeks=weeks)
    use = (panel.timestamps >= start) & (panel.timestamps < before) & panel.valid_hour
    if exclude_dates:
        excluded = {pd.Timestamp(d).date() for d in exclude_dates}
        use &= ~np.isin(panel.timestamps.date, list(excluded))
    profile, counts = hour_of_week_profile(panel, use, min_obs)
    return HourOfWeekBaseline(profile, counts, start, before)


def hour_of_week_profile(panel: GridPanel, use: np.ndarray, min_obs: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Per-cell median by hour-of-week over the hours selected by ``use`` (callers enforce validity/time rules)."""
    rows = np.flatnonzero(use)
    values = np.asarray(panel.values[rows], dtype=np.float64)
    how = hour_of_week(panel.timestamps[rows])
    profile = np.full((HOURS_PER_WEEK, values.shape[1]), np.nan)
    counts = np.zeros((HOURS_PER_WEEK, values.shape[1]), dtype=np.int32)
    for slot in range(HOURS_PER_WEEK):
        block = values[how == slot]
        if len(block):
            counts[slot] = np.isfinite(block).sum(axis=0)
            with np.errstate(all="ignore"):
                profile[slot] = np.nanmedian(block, axis=0) if np.isfinite(block).any() else np.nan
    profile[counts < min_obs] = np.nan
    return profile, counts


def counterfactual_baseline(
    panel: GridPanel,
    event_start: pd.Timestamp,
    event_end: pd.Timestamp,
    weeks_before: int = 6,
    weeks_after: int = 6,
    min_obs: int = 3,
    exclude_dates: Optional[Iterable[pd.Timestamp]] = None,
    buffer_days: int = 1,
) -> HourOfWeekBaseline:
    """Label-only counterfactual: hour-of-week median over clean weeks around (not including) the event.

    For constructing outcome labels, not model inputs: it reads post-event weeks. Hours within ``buffer_days`` of
    the event, invalid hours and ``exclude_dates`` (holidays, wet days, other events) are skipped.
    """
    tz = panel.timestamps.tz
    start = _localize(event_start, tz)
    end = _localize(event_end, tz)
    lo = start.normalize() - pd.Timedelta(days=buffer_days)
    hi = end.normalize() + pd.Timedelta(days=buffer_days + 1)
    ts = panel.timestamps
    use = panel.valid_hour & (
        ((ts >= start - pd.Timedelta(weeks=weeks_before)) & (ts < lo))
        | ((ts >= hi) & (ts < end + pd.Timedelta(weeks=weeks_after)))
    )
    if exclude_dates:
        use &= ~np.isin(ts.date, list({pd.Timestamp(d).date() for d in exclude_dates}))
    profile, counts = hour_of_week_profile(panel, use, min_obs)
    return HourOfWeekBaseline(
        profile, counts, start - pd.Timedelta(weeks=weeks_before), end + pd.Timedelta(weeks=weeks_after)
    )


def _localize(value: pd.Timestamp, tz) -> pd.Timestamp:
    value = pd.Timestamp(value)
    return value.tz_localize(tz) if value.tzinfo is None else value.tz_convert(tz)


@dataclass
class LogRatioDecomposition:
    log_ratio: np.ndarray  # (T, N) log((A+1)/(B+1))
    city_factor: np.ndarray  # (T,) cross-cell median of log_ratio
    idiosyncratic: np.ndarray  # (T, N) log_ratio - city_factor


def decompose_log_ratio(observed: np.ndarray, expected: np.ndarray, min_expected: float = 1.0) -> LogRatioDecomposition:
    """Separates the city-wide common factor from cell-specific deviations.

    Cells whose expected activity is below ``min_expected`` are excluded (NaN) because their ratios are noise.
    """
    observed = np.asarray(observed, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    with np.errstate(all="ignore"):
        log_ratio = np.log((observed + 1.0) / (expected + 1.0))
    log_ratio[~(expected >= min_expected)] = np.nan
    finite_rows = np.isfinite(log_ratio).any(axis=1)
    city = np.full(log_ratio.shape[0], np.nan)
    if finite_rows.any():
        city[finite_rows] = np.nanmedian(log_ratio[finite_rows], axis=1)
    return LogRatioDecomposition(log_ratio, city, log_ratio - city[:, None])
