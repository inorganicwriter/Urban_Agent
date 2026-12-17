"""Pre-event features per spatial unit (phase 3), with a structural leakage guard.

Leakage guard: every mobility feature is computed from :func:`pre_event_view`, a *copy* of the panel restricted to
hours strictly before the cut-off. Nothing after the cut-off is reachable from that object, and
:func:`assert_pre_event` re-checks it. The cut-off defaults to 24 hours before event onset (day-ahead setting).

Feature groups (column prefixes):

* ``m_`` mobility rhythm, from the last ``rhythm_weeks`` before the cut-off;
* ``h_`` historical micro-perturbation response (earlier rain days and holidays before the cut-off);
* ``b_`` built environment / static context (time-invariant, joined separately, see :mod:`static_features`);
* ``e_`` event exposure (forecast-side hazard description of the event itself).

Calendar exclusions (holidays, adjusted workdays) and invalid hours are removed before rhythm statistics.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional, Set
import warnings

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from urban_resilience.grid.baseline import HOURS_PER_WEEK, hour_of_week, hour_of_week_profile
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec

DEFAULT_LEAD = pd.Timedelta(hours=24)
DAYTIME = (9, 21)  # hours used for perturbation responses


class LeakageError(RuntimeError):
    """Raised when a feature input reaches at or beyond the cut-off."""


def _local(value, tz) -> pd.Timestamp:
    value = pd.Timestamp(value)
    return value.tz_localize(tz) if value.tzinfo is None else value.tz_convert(tz)


def pre_event_view(panel: GridPanel, cutoff: pd.Timestamp, lookback_weeks: int) -> GridPanel:
    """Copy of ``panel`` with only hours in ``[cutoff - lookback, cutoff)``."""
    cutoff = _local(cutoff, panel.timestamps.tz)
    keep = (panel.timestamps < cutoff) & (panel.timestamps >= cutoff - pd.Timedelta(weeks=lookback_weeks))
    rows = np.flatnonzero(keep)
    if not len(rows):
        raise ValueError(f"No panel hours before {cutoff}")
    view = GridPanel(
        panel.timestamps[rows],
        np.array(panel.values[rows], dtype=np.float32),
        panel.valid_hour[rows].copy(),
        panel.cells,
        panel.scale_m,
        dict(panel.metadata, view_cutoff=cutoff.isoformat()),
    )
    assert_pre_event(view, cutoff)
    return view


def assert_pre_event(view: GridPanel, cutoff: pd.Timestamp) -> None:
    if len(view.timestamps) and view.timestamps.max() >= _local(cutoff, view.timestamps.tz):
        raise LeakageError(f"Feature input reaches {view.timestamps.max()} >= cut-off {cutoff}")


def _masked(view: GridPanel, exclude_dates: Iterable[pd.Timestamp]) -> np.ndarray:
    values = view.masked().astype(np.float64)
    excluded = {pd.Timestamp(d).date() for d in exclude_dates}
    if excluded:
        values[np.isin(view.timestamps.date, list(excluded))] = np.nan
    return values


def _daily(values: np.ndarray, timestamps: pd.DatetimeIndex, min_hours: int = 20) -> pd.DataFrame:
    frame = pd.DataFrame(values, index=timestamps)
    days = frame.index.normalize()
    totals = frame.groupby(days).sum(min_count=1)
    counts = frame.notna().groupby(days).sum()
    totals[counts < min_hours] = np.nan
    return totals * (24.0 / counts.clip(lower=1))  # scale up the few missing hours


def _day_type(dates: pd.DatetimeIndex, adjusted_workdays: Set[Any]) -> np.ndarray:
    """True for working days (Mon-Fri or adjusted workdays)."""
    adjusted = {pd.Timestamp(d).date() for d in adjusted_workdays}
    return (dates.dayofweek < 5) | np.isin(dates.date, list(adjusted))


def _entropy(profile: np.ndarray) -> np.ndarray:
    p = profile / np.clip(profile.sum(axis=0, keepdims=True), 1e-12, None)
    with np.errstate(divide="ignore", invalid="ignore"):
        h = -np.nansum(np.where(p > 0, p * np.log(p), 0.0), axis=0)
    return h / np.log(profile.shape[0])


def _js_divergence(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    p = a / np.clip(a.sum(axis=0, keepdims=True), 1e-12, None)
    q = b / np.clip(b.sum(axis=0, keepdims=True), 1e-12, None)
    m = 0.5 * (p + q)

    def kl(x, y):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.nansum(np.where(x > 0, x * np.log(x / np.where(y > 0, y, 1)), 0.0), axis=0)

    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _n_peaks(profile: np.ndarray, rel: float = 0.5) -> np.ndarray:
    smooth = (np.roll(profile, 1, axis=0) + profile + np.roll(profile, -1, axis=0)) / 3.0
    peak = (smooth > np.roll(smooth, 1, axis=0)) & (smooth >= np.roll(smooth, -1, axis=0))
    peak &= smooth >= rel * np.nanmax(smooth, axis=0, keepdims=True)
    return peak.sum(axis=0).astype(float)


def _lag_corr(x: np.ndarray, lag: int) -> np.ndarray:
    a, b = x[:-lag], x[lag:]
    ok = np.isfinite(a) & np.isfinite(b)
    n = ok.sum(axis=0)
    a0, b0 = np.where(ok, a, 0.0), np.where(ok, b, 0.0)
    with np.errstate(all="ignore"):
        ma, mb = a0.sum(axis=0) / n, b0.sum(axis=0) / n
        cov = np.where(ok, (a - ma) * (b - mb), 0.0).sum(axis=0) / n
        va = np.where(ok, (a - ma) ** 2, 0.0).sum(axis=0) / n
        vb = np.where(ok, (b - mb) ** 2, 0.0).sum(axis=0) / n
        r = cov / np.sqrt(va * vb)
    r[n < 48] = np.nan
    return r


def mobility_rhythm_features(
    view: GridPanel,
    exclude_dates: Iterable[pd.Timestamp] = (),
    adjusted_workdays: Iterable[pd.Timestamp] = (),
    neighbours: int = 8,
) -> pd.DataFrame:
    """``m_`` features from a pre-event view (see module docstring for the leakage contract)."""
    values = _masked(view, exclude_dates)
    ts = view.timestamps
    daily = _daily(values, ts)
    workday_days = _day_type(daily.index, adjusted_workdays)
    hour = ts.hour.to_numpy()
    row_workday = _day_type(ts.normalize(), adjusted_workdays)
    with np.errstate(all="ignore"):
        wd_profile = np.vstack([np.nanmean(values[(hour == h) & row_workday], axis=0) for h in range(24)])
        we_profile = np.vstack([np.nanmean(values[(hour == h) & ~row_workday], axis=0) for h in range(24)])
        wd_daily = daily[workday_days]
        we_daily = daily[~workday_days]
        log_daily = np.log1p(daily)
        logx = np.log1p(values)
        profile, _ = hour_of_week_profile(
            GridPanel(ts, logx.astype(np.float32), np.isfinite(logx).any(axis=1), view.cells), np.ones(len(ts), bool), 1
        )
        resid = logx - profile[hour_of_week(ts)]
        r2 = 1.0 - np.nanvar(resid, axis=0) / np.nanvar(logx, axis=0)
        # day-to-day deviations relative to the unit's own day-type mean (for neighbour synchrony)
        dev_values = log_daily.to_numpy().copy()
        for mask in (workday_days, ~workday_days):
            if mask.any():
                dev_values[mask] -= np.nanmean(dev_values[mask], axis=0)
    features = pd.DataFrame(index=view.cells.index)
    features["m_log_volume"] = np.log1p(daily.mean().to_numpy())
    features["m_entropy_workday"] = _entropy(wd_profile)
    features["m_entropy_weekend"] = _entropy(we_profile)
    features["m_peak_trough_workday"] = np.log(
        (np.nanmax(wd_profile, axis=0) + 1) / (np.nanmin(wd_profile, axis=0) + 1)
    )
    features["m_n_peaks_workday"] = _n_peaks(wd_profile)
    features["m_weekend_ratio"] = np.log((we_daily.mean() + 1) / (wd_daily.mean() + 1)).to_numpy()
    features["m_daytype_divergence"] = _js_divergence(wd_profile, we_profile)
    features["m_daily_cv_workday"] = np.log1p(wd_daily).std().to_numpy()
    features["m_lag24_autocorr"] = _lag_corr(logx, 24)
    features["m_lag168_autocorr"] = _lag_corr(logx, HOURS_PER_WEEK) if len(ts) > 2 * HOURS_PER_WEEK else np.nan
    features["m_weekly_profile_r2"] = r2
    # neighbour synchrony: correlation of the unit's daily deviations with its k nearest units' mean deviation
    xy = view.cells[["x_km", "y_km"]].to_numpy()
    k = min(neighbours + 1, len(xy))
    if k > 1:
        _, idx = cKDTree(xy).query(xy, k=k)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # days where all neighbours are missing
            neigh = np.nanmean(dev_values[:, idx[:, 1:]], axis=2)
        both = np.isfinite(dev_values) & np.isfinite(neigh)
        sync = np.full(dev_values.shape[1], np.nan)
        for i in range(dev_values.shape[1]):
            if both[:, i].sum() >= 7:
                sync[i] = np.corrcoef(dev_values[both[:, i], i], neigh[both[:, i], i])[0, 1]
        features["m_neighbour_sync"] = sync
    features["m_valid_days"] = daily.notna().sum().to_numpy()
    return features


def perturbation_response_features(
    view: GridPanel,
    wet_dates: Iterable[pd.Timestamp],
    holiday_dates: Iterable[pd.Timestamp],
    exclude_dates: Iterable[pd.Timestamp] = (),
) -> pd.DataFrame:
    """``h_`` features: how each unit's daytime activity moved on earlier perturbation days, before the cut-off.

    For each perturbation day the unit's daytime (09-21) log ratio against its hour-of-week profile (built from the
    view's ordinary days) is taken, minus the citywide median of that ratio, then averaged over days.
    """
    ts = view.timestamps
    wet = {pd.Timestamp(d).date() for d in wet_dates}
    hol = {pd.Timestamp(d).date() for d in holiday_dates}
    special = wet | hol | {pd.Timestamp(d).date() for d in exclude_dates}
    ordinary = view.valid_hour & ~np.isin(ts.date, list(special))
    profile, _ = hour_of_week_profile(view, ordinary, 1)
    expected = profile[hour_of_week(ts)]
    values = view.masked().astype(np.float64)
    with np.errstate(all="ignore"):
        log_ratio = np.log((values + 1.0) / (expected + 1.0))
    daytime = (ts.hour >= DAYTIME[0]) & (ts.hour < DAYTIME[1])
    out = pd.DataFrame(index=view.cells.index)
    for name, days in (("rain", wet), ("holiday", hol)):
        responses = []
        for day in sorted(days):
            rows = (ts.date == day) & daytime & view.valid_hour
            if rows.sum() < 8:
                continue
            with np.errstate(all="ignore"):
                unit = np.nanmean(log_ratio[rows], axis=0)
            responses.append(unit - np.nanmedian(unit))
        if responses:
            with np.errstate(all="ignore"):
                out[f"h_{name}_response"] = np.nanmean(np.vstack(responses), axis=0)
        else:
            out[f"h_{name}_response"] = np.nan
        out[f"h_{name}_days"] = len(responses)
    return out


def event_exposure_features(precip, cells: pd.DataFrame, spec: EventSpec) -> pd.DataFrame:
    """``e_`` features from the precipitation at each unit (``PrecipitationSeries.at_locations``, WGS-84 coordinates).

    Rain features are NaN when the product does not cover every shock hour: a sum over missing hours is not 0 mm.
    """
    from urban_resilience.grid.crs import gcj02_to_wgs84

    lon, lat = gcj02_to_wgs84(cells["longitude"].to_numpy(), cells["latitude"].to_numpy())
    # summed in the product's own dtype (float32 for the gridded archive), as the registered features were
    rain = np.asarray(precip.at_locations(lon, lat, spec.onset, spec.shock_end)["precip_mm"])
    out = pd.DataFrame(index=cells.index)
    if rain.shape[0] < spec.shock_hours or not len(cells):
        out["e_rain_total_mm"] = np.nan
        out["e_rain_max_hourly_mm"] = np.nan
    else:
        out["e_rain_total_mm"] = rain.sum(axis=0)
        out["e_rain_max_hourly_mm"] = rain.max(axis=0)
    out["e_shock_hours"] = spec.shock_hours
    midpoint = spec.onset + (spec.shock_end - spec.onset) / 2
    out["e_weekend"] = float(midpoint.dayofweek >= 5)
    out["e_onset_hour"] = spec.onset.hour
    return out


def build_event_features(
    panel: GridPanel,
    spec: EventSpec,
    static: Optional[pd.DataFrame] = None,
    precip=None,
    wet_dates: Iterable[pd.Timestamp] = (),
    holiday_dates: Iterable[pd.Timestamp] = (),
    adjusted_workdays: Iterable[pd.Timestamp] = (),
    lead: pd.Timedelta = DEFAULT_LEAD,
    rhythm_weeks: int = 8,
    history_weeks: int = 26,
) -> pd.DataFrame:
    """Full feature table for one event; every mobility input is cut at ``onset - lead``."""
    cutoff = spec.onset - lead
    calendar = set(holiday_dates) | set(adjusted_workdays)
    rhythm_view = pre_event_view(panel, cutoff, rhythm_weeks)
    features = mobility_rhythm_features(rhythm_view, set(wet_dates) | calendar, adjusted_workdays)
    history_view = pre_event_view(panel, cutoff, history_weeks)
    features = features.join(perturbation_response_features(history_view, wet_dates, holiday_dates, adjusted_workdays))
    if precip is not None:
        features = features.join(event_exposure_features(precip, panel.cells, spec))
    if static is not None:
        features = features.join(static.reindex(features.index))
    features.attrs.update({"cutoff": cutoff.isoformat(), "rhythm_weeks": rhythm_weeks, "history_weeks": history_weeks})
    return features


def run_phase3(panel_names: Iterable[str] = ("500m", "1000m", "2000m", "expanded")) -> dict:
    """Builds feature tables for every eligible event and panel under ``outputs/grid/features/``."""
    from pathlib import Path

    from urban_resilience.config import ProjectPaths
    from urban_resilience.data import default_beijing_bundle
    from urban_resilience.grid.events import wet_dates
    from urban_resilience.grid.static_features import static_features_for_panels

    root = ProjectPaths.OUTPUTS_DIR / "grid"
    bundle = default_beijing_bundle(grid_root=root)
    panels: dict = {}
    for name in panel_names:
        if name == "expanded" and not (root / "expanded_500m" / "meta.json").is_file():
            continue  # optional panel
        panels[name] = bundle.load_panel(name)
    # build any missing per-cell static cache (full 500 m lattice), then read static features from the bundle's
    # provider, the same source as the placebo benchmark (evaluation._feature_context)
    static_features_for_panels(bundle.load_panel("500m").cells, {})
    static = {name: bundle.load_static(name, panel.unit_ids, validate=True) for name, panel in panels.items()}
    wet_by_product: dict = {}
    holidays = bundle.calendar.holiday_dates()
    adjusted = bundle.calendar.adjusted_workdays()
    report = {}
    for spec in bundle.events.load_events():
        # the rainfall product of the event's own period (raises when it is missing, instead of reading zeros)
        precip = bundle.precip_covering(spec.onset, spec.shock_end)
        key = (precip.source, str(precip.times[0]), str(precip.times[-1]))
        if key not in wet_by_product:
            wet_by_product[key] = wet_dates(precip.city_daily(), city_mm=2.0, point_mm=10.0)
        wet = wet_by_product[key]
        own = {pd.Timestamp(d) for d in spec.window(spec.onset.tz).date}
        for name, panel in panels.items():
            table = build_event_features(
                panel,
                spec,
                static=static[name],
                precip=precip,
                wet_dates=wet - own,
                holiday_dates=holidays,
                adjusted_workdays=adjusted,
            )
            directory = Path(root / "features" / spec.event_id / name)
            directory.mkdir(parents=True, exist_ok=True)
            table.to_csv(directory / "features.csv", index_label="unit_id")
            report[f"{spec.event_id}/{name}"] = {
                "units": len(table),
                "cutoff": table.attrs["cutoff"],
                "nan_share": {c: round(float(table[c].isna().mean()), 3) for c in table.columns},
            }
    (root / "features" / "report.json").write_text(pd.Series(report).to_json(indent=2), encoding="utf-8")
    return report
