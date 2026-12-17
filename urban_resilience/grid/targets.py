"""Builds the grid event registry and per-unit resilience targets (phase 2 outputs).

* ``data/beijing_sources/grid_events.json`` -- weather-only event list with eligibility flags (no mobility data,
  safe to version).
* ``outputs/grid/targets/<event_id>/<scale>m/`` -- ``units.csv`` (metrics, placebo z/p), ``curves.npz``
  (deficit curves) and ``summary.json`` (city curve, placebo shares). Internal-use data, git-ignored.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths
from urban_resilience.data.calendar import HOLIDAY_CALENDAR as HOLIDAYS
from urban_resilience.data.registry import EVENT_REGISTRY, load_grid_events  # noqa: F401 - re-exported
from urban_resilience.fileio import write_text_atomic
from urban_resilience.grid.baseline import load_calendar_exclusions
from urban_resilience.grid.crs import gcj02_to_wgs84
from urban_resilience.grid.events import (
    eligibility_flags,
    screen_rain_events,
    spec_to_dict,
    wet_and_event_dates,
)
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec, compute_response, placebo_test

TARGETS_DIR = ProjectPaths.OUTPUTS_DIR / "grid" / "targets"
NOISE_BAND_SD = 2.0
PRIMARY_TARGETS = ("excess_drop", "excess_cumulative_loss")  # decision 2A, 2026-11-20


PEAK_FRACTION = 0.5
PEAK_MIN_HOURS = 3
SHRINK_K = 5.0  # pseudo-placebos of pooled noise added to each unit's placebo variance
STANDARDISED = ("drop", "cumulative_loss", "shock_loss")  # metrics given a shrunk standardised excess


def peak_spec(
    spec: EventSpec, city_hourly: pd.Series, fraction: float = PEAK_FRACTION, min_hours: int = PEAK_MIN_HOURS
) -> EventSpec:
    """Sub-window of the shock where citywide hourly rain >= ``fraction`` x its maximum (weather only).

    The overall analysis window keeps its end: the horizon is extended by the hours cut from the shock's tail.
    """
    rain = city_hourly[(city_hourly.index >= spec.onset) & (city_hourly.index < spec.shock_end)]
    if rain.empty or not np.isfinite(rain.max()) or rain.max() <= 0:
        return spec
    strong = rain.index[rain >= fraction * rain.max()]
    start, end = strong[0], strong[-1] + pd.Timedelta(hours=1)
    while (end - start) / pd.Timedelta(hours=1) < min_hours:
        start = max(spec.onset, start - pd.Timedelta(hours=1))
        end = min(spec.shock_end, end + pd.Timedelta(hours=1))
        if start == spec.onset and end == spec.shock_end:
            break
    horizon = spec.horizon_hours + int((spec.shock_end - end) / pd.Timedelta(hours=1))
    return EventSpec(
        f"{spec.event_id}__peak",
        start,
        end,
        spec.hazard_type,
        spec.pre_hours,
        horizon,
        {**spec.notes, "peak_of": spec.event_id, "peak_fraction": fraction},
    )


def shrunk_standardised_excess(
    value: np.ndarray, null_stack: np.ndarray, volume: np.ndarray, k: float = SHRINK_K, bins: int = 10
) -> np.ndarray:
    """(value - placebo mean) / shrunk placebo s.d.; per-unit variance is pooled toward its volume decile's median.

    With few placebos a unit's own s.d. is noisy, so its variance is blended with the median variance of units of
    similar expected volume, weighting the pooled variance as ``k`` extra placebos.
    """
    n = np.isfinite(null_stack).sum(axis=0)
    with np.errstate(all="ignore"):
        mean = np.nanmean(null_stack, axis=0)
        var = np.nanvar(null_stack, axis=0, ddof=1)
    deciles = pd.qcut(pd.Series(volume).rank(method="first"), bins, labels=False, duplicates="drop").to_numpy()
    pooled = pd.Series(var).groupby(deciles).transform("median").to_numpy()
    shrunk = (np.nan_to_num(var) * np.maximum(n - 1, 0) + k * pooled) / (np.maximum(n - 1, 0) + k)
    with np.errstate(all="ignore"):
        return (value - mean) / np.sqrt(shrunk)


def _placebo_block(panel, spec, result, exclude, max_weeks, prefix):
    """Placebo statistics for one spec, columns prefixed; returns (frame or None, null_stack or None, summary)."""
    placebo = placebo_test(panel, spec, result, exclude_dates=exclude, max_weeks=max_weeks)
    if placebo.get("status") != "ok":
        return None, None, placebo
    per_unit = placebo.pop("per_unit")
    stack = placebo.pop("null_stack")
    volume = result.metrics["expected_mean"].to_numpy()
    for m in STANDARDISED:
        per_unit[f"std_excess_{m}"] = shrunk_standardised_excess(result.metrics[m].to_numpy(), stack[m], volume)
    return per_unit.add_prefix(prefix), stack, placebo


def build_grid_event_registry(
    panel: GridPanel,
    precip,  # urban_resilience.data.gridded_precip.GriddedPrecip
    registry: Dict[str, Any],
    path: Path | str = EVENT_REGISTRY,
    holidays: Optional[Iterable[pd.Timestamp]] = None,
) -> List[Dict[str, Any]]:
    """Screens rain events from precipitation over the panel period and records eligibility flags.

    ``holidays`` are the holiday dates (no padding: eligibility adds its own +-1 day), by default from the registered
    holiday calendar.

    Only the period both the panel and the rainfall product cover is re-screened. Registered events outside it (for
    instance test-period events integrated from other data) cannot be screened again from these inputs, so they are
    kept unchanged instead of being dropped from the registry.
    """
    city_hourly = precip.city_hourly()
    daily = precip.city_daily()
    events = screen_rain_events(city_hourly, daily["max_point_mm"], start=panel.timestamps[0], end=panel.timestamps[-1])
    tz = panel.timestamps.tz
    lo = max(panel.timestamps[0], precip.times[0].tz_convert(tz))
    hi = min(panel.timestamps[-1], precip.times[-1].tz_convert(tz))
    path = Path(path)
    previous = json.loads(path.read_text(encoding="utf-8")).get("events", []) if path.is_file() else []
    screened_ids = {spec.event_id for spec in events}

    def onset(record: Dict[str, Any]) -> pd.Timestamp:
        value = pd.Timestamp(record["onset"])
        return value.tz_localize(tz) if value.tzinfo is None else value.tz_convert(tz)

    kept = [r for r in previous if r["event_id"] not in screened_ids and not (lo <= onset(r) < hi)]
    if holidays is None:
        holidays = load_calendar_exclusions(HOLIDAYS, holiday_pad_days=0)  # eligibility adds its own +-1 day
    blocked = wet_and_event_dates(daily, events)
    valid = pd.Series(panel.valid_hour, index=panel.timestamps)
    records = []
    for spec in events:
        others = blocked - {pd.Timestamp(d) for d in spec.window(spec.onset.tz).date}
        flags = eligibility_flags(
            spec, valid, holidays, registry.get("quality_gate", {}).get("excluded_intervals", []), others
        )
        records.append({**spec_to_dict(spec), "flags": flags})
    if kept:
        records = sorted(records + kept, key=onset)
    payload = {
        "selection": "weather only: gridded model precipitation (see precip_source), lattice point daily >= 25 mm or "
        "city-mean daily >= 10 mm; "
        "shock = first..last hour with city-mean >= 0.3 mm/h; mobility never consulted",
        "precip_source": precip.source,
        "caveat": "Gridded model precipitation (see precip_source) smooths convective rain; station totals can be "
        "several times higher.",
        "events": records,
    }
    if kept:
        payload["kept_outside_screened_period"] = {
            "period": [lo.isoformat(), hi.isoformat()],
            "event_ids": [r["event_id"] for r in kept],
        }
    write_text_atomic(path, json.dumps(payload, ensure_ascii=False, indent=2, default=str))
    return records


def build_event_targets(
    panels: Dict[Any, GridPanel],
    events: Iterable[EventSpec],
    blocked_dates: Iterable[pd.Timestamp],
    output_root: Path | str = TARGETS_DIR,
    max_placebo_weeks: int = 16,
    city_hourly: Optional[pd.Series | Dict[str, pd.Series]] = None,
    calendar_exclusions: Optional[Iterable[pd.Timestamp]] = None,
) -> Dict[str, Any]:
    """Computes curves, metrics and placebo statistics per event and scale; returns a compact summary.

    ``city_hourly`` (for the rain-peak window) is one series or, when events come from different rainfall products,
    a mapping ``event_id -> series``. ``calendar_exclusions`` (holidays padded by a day, adjusted workdays) default to
    the registered holiday calendar.
    """
    output_root = Path(output_root)
    holidays = (
        load_calendar_exclusions(HOLIDAYS, holiday_pad_days=1) if calendar_exclusions is None else calendar_exclusions
    )
    exclude = set(pd.Timestamp(d) for d in blocked_dates) | set(holidays)
    report: Dict[str, Any] = {}
    for spec in events:
        own_days = {pd.Timestamp(d) for d in spec.window(spec.onset.tz).date}
        event_exclude = (exclude - own_days) | own_days  # own days never serve as baseline either way
        for scale, panel in sorted(panels.items(), key=lambda kv: panel_key(kv[0])):
            result = compute_response(panel, spec, exclude_dates=event_exclude)
            placebo = placebo_test(panel, spec, result, exclude_dates=event_exclude, max_weeks=max_placebo_weeks)
            if placebo.get("status") == "ok":
                # Recovery means returning inside the unit's own ordinary-day noise band (at least 5%).
                noise = placebo["per_unit"]
                tol = np.fmax(0.05, NOISE_BAND_SD * noise["deficit_noise_sd"].to_numpy())
                rel_tol = np.fmax(0.05, NOISE_BAND_SD * noise["rel_deficit_noise_sd"].to_numpy())
                result = compute_response(
                    panel, spec, exclude_dates=event_exclude, recovery_tolerance=tol, rel_recovery_tolerance=rel_tol
                )
            keep = ("district", "longitude", "latitude", "col", "row", "unit_scale_m", "member_count")
            units = panel.cells[[c for c in keep if c in panel.cells]]
            table = units.join(result.metrics)
            if placebo.get("status") == "ok":
                per_unit = placebo.pop("per_unit")
                null_stack = placebo.pop("null_stack")
                volume = result.metrics["expected_mean"].to_numpy()
                for m in STANDARDISED:
                    per_unit[f"std_excess_{m}"] = shrunk_standardised_excess(
                        result.metrics[m].to_numpy(), null_stack[m], volume
                    )
                table = table.join(per_unit)
            peak_summary = None
            peak_written = False
            hourly = city_hourly.get(spec.event_id) if isinstance(city_hourly, dict) else city_hourly
            if hourly is not None:
                peak = peak_spec(spec, hourly)
                if peak.onset != spec.onset or peak.shock_end != spec.shock_end:
                    peak_result = compute_response(panel, peak, exclude_dates=event_exclude)
                    peak_metrics = peak_result.metrics[["drop", "cumulative_loss", "rel_drop", "rel_cumulative_loss"]]
                    table = table.join(peak_metrics.add_prefix("peak_"))
                    block, peak_stack, peak_summary = _placebo_block(
                        panel, peak, peak_result, event_exclude, max_placebo_weeks, "peak_"
                    )
                    if block is not None:
                        table = table.join(block)
                        np.savez_compressed(
                            _ensure_dir(output_root / spec.event_id / panel_key(scale)) / "placebo_metrics_peak.npz",
                            onsets=np.asarray(peak_summary["placebo_onsets"]),
                            unit_ids=np.asarray(peak_result.unit_ids),
                            **peak_stack,
                        )
                        peak_written = True
                    peak_summary = {
                        "window": [peak.onset.isoformat(), peak.shock_end.isoformat()],
                        "placebos": len(peak_summary.get("placebo_onsets", [])),
                    }
            directory = output_root / spec.event_id / panel_key(scale)
            directory.mkdir(parents=True, exist_ok=True)
            table.to_csv(directory / "units.csv", index_label="unit_id")
            # placebo stacks of an earlier build must not outlive the targets they belonged to
            if placebo.get("status") != "ok":
                (directory / "placebo_metrics.npz").unlink(missing_ok=True)
            if not peak_written:
                (directory / "placebo_metrics_peak.npz").unlink(missing_ok=True)
            if placebo.get("status") == "ok":
                # Per-placebo unit metrics, for placebo benchmarks of downstream prediction tests.
                np.savez_compressed(
                    directory / "placebo_metrics.npz",
                    onsets=np.asarray(placebo["placebo_onsets"]),
                    unit_ids=np.asarray(result.unit_ids),
                    **null_stack,
                )
            np.savez_compressed(
                directory / "curves.npz",
                hours_from_onset=result.hours_from_onset,
                deficit=result.deficit.astype(np.float32),
                relative_deficit=result.relative_deficit.astype(np.float32),
                city_deficit=result.city_deficit.astype(np.float32),
                unit_ids=np.asarray(result.unit_ids),
            )
            ident = table[table["identifiable"]]
            summary = {
                "event": spec_to_dict(spec),
                "panel": panel_key(scale),
                "units": len(table),
                "identifiable_units": int(len(ident)),
                "city_peak_deficit": float(
                    np.nanmax(result.city_deficit[spec.pre_hours : spec.pre_hours + spec.shock_hours])
                ),
                "median": {
                    m: float(ident[m].median())
                    for m in ("drop", "cumulative_loss", "rel_drop", "recovery_hours", "recovery_level", "tau")
                },
                "tau_identified_share": float(ident["tau"].notna().mean()) if len(ident) else 0.0,
                "recovery_censored_share": float(ident["recovery_censored"].mean()) if len(ident) else 0.0,
                "placebo": {k: v for k, v in placebo.items()},
                "peak": peak_summary,
            }
            (directory / "summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding="utf-8"
            )
            report[f"{spec.event_id}/{panel_key(scale)}"] = summary
    return report


def target_diagnostics(
    event_ids: List[str],
    scales: Iterable[Any],
    precip=None,
    events: Optional[Dict[str, EventSpec]] = None,
    root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Cross-event consistency of unit responses (raw and placebo-adjusted) and their link to local rainfall.

    Placebo-adjusted = event metric minus the unit's mean over its placebo windows; this removes unit-specific
    structure that also appears on ordinary days. Event pairs that are close in time share reference weeks, so
    their agreement is partly mechanical; ``days_apart`` is reported for that reason. ``precip`` is one rainfall
    product or a mapping ``event_id -> product``.
    """
    from scipy.stats import spearmanr

    metrics = ("drop", "cumulative_loss", "rel_drop", "rel_cumulative_loss")
    out: Dict[str, Any] = {}
    for scale in scales:
        tables = {e: load_targets(e, scale, root) for e in event_ids}
        ok = np.logical_and.reduce([t["identifiable"].to_numpy() for t in tables.values()])
        pairs = []
        for i, a in enumerate(event_ids):
            for b in event_ids[i + 1 :]:
                row: Dict[str, Any] = {"a": a, "b": b}
                if events:
                    row["days_apart"] = abs((events[b].onset - events[a].onset).days)
                for m in metrics:
                    ra, rb = tables[a][m].to_numpy()[ok], tables[b][m].to_numpy()[ok]
                    ea = ra - tables[a][f"{m}_null_mean"].to_numpy()[ok]
                    eb = rb - tables[b][f"{m}_null_mean"].to_numpy()[ok]
                    row[f"{m}_raw"] = float(spearmanr(ra, rb, nan_policy="omit").statistic)
                    row[f"{m}_placebo_adjusted"] = float(spearmanr(ea, eb, nan_policy="omit").statistic)
                pairs.append(row)
        rain_links = {}
        if precip is not None and events:
            for e, table in tables.items():
                product = precip.get(e) if isinstance(precip, dict) else precip
                if product is None:
                    continue
                # unit coordinates are GCJ-02 (Gaode); rainfall products are read at WGS-84 locations
                lon, lat = gcj02_to_wgs84(table["longitude"].to_numpy(), table["latitude"].to_numpy())
                window = product.at_locations(lon, lat, events[e].onset, events[e].shock_end)["precip_mm"]
                if np.asarray(window).shape[0] < events[e].shock_hours:
                    continue  # the product does not cover this event: no rain link rather than a dry one
                rain = np.asarray(window).sum(axis=0)
                keep = table["identifiable"].to_numpy()
                rain_links[e] = {
                    m: float(
                        spearmanr(
                            rain[keep], (table[m] - table[f"{m}_null_mean"]).to_numpy()[keep], nan_policy="omit"
                        ).statistic
                    )
                    for m in metrics
                }
        out[panel_key(scale)] = {
            "units_identifiable_in_all": int(ok.sum()),
            "pairs": pairs,
            "local_rain_vs_adjusted": rain_links,
        }
    return out


def run_phase2(
    scales: Iterable[int] = (500, 1000, 2000), rebuild_registry: bool = True, include_expanded: bool = True
) -> Dict[str, Any]:
    """Rebuilds the event registry (optionally) and the targets of every eligible event and panel.

    Rainfall is read from the product covering each event's own period (``CityDataBundle.precip_covering``): wet-day
    exclusions, the rain-peak window and the rain diagnostics of a test-period event use the test-period product.
    """
    from urban_resilience.data import default_beijing_bundle
    from urban_resilience.grid.build import load_registry

    bundle = default_beijing_bundle(sources_root=EVENT_REGISTRY.parent)
    base = bundle.load_panel("500m")
    if rebuild_registry or not EVENT_REGISTRY.is_file():
        precip = bundle.load_precip(year=int(base.timestamps[0].year))  # screening covers the 500 m panel's period
        holidays = bundle.calendar.calendar_exclusions(holiday_pad_days=0)
        build_grid_event_registry(base, precip, load_registry(), holidays=holidays)
    all_events = bundle.events.load_events(eligible_only=False)
    eligible = bundle.events.load_events(eligible_only=True)
    blocked = bundle.blocked_dates(all_events)
    products = {e.event_id: bundle.precip_covering(e.onset, e.shock_end) for e in eligible}
    panels: Dict[Any, GridPanel] = {
        scale: (base if scale == 500 else bundle.load_panel(f"{scale}m")) for scale in scales
    }
    if include_expanded and "expanded" in bundle.mobility.available_panels():
        panels["expanded"] = bundle.load_panel("expanded")
    city_hourly = {e: p.city_hourly() for e, p in products.items()}
    report = build_event_targets(
        panels,
        eligible,
        blocked,
        city_hourly=city_hourly,
        calendar_exclusions=bundle.calendar.calendar_exclusions(holiday_pad_days=1),
    )
    if len(eligible) >= 2:
        diagnostics = target_diagnostics(
            [e.event_id for e in eligible], panels.keys(), products, {e.event_id: e for e in eligible}
        )
        (TARGETS_DIR / "diagnostics.json").write_text(json.dumps(diagnostics, indent=2), encoding="utf-8")
    return report


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def panel_key(scale: Any) -> str:
    """Directory/label for a panel: ints are lattice scales in metres, strings (e.g. "expanded") pass through."""
    return f"{scale}m" if isinstance(scale, (int, np.integer)) else str(scale)


def load_targets(event_id: str, scale_m: Any = 500, root: Optional[Path | str] = None) -> pd.DataFrame:
    """Saved per-unit targets of one event and scale."""
    path = Path(root or TARGETS_DIR) / event_id / panel_key(scale_m) / "units.csv"
    return pd.read_csv(path, index_col="unit_id", dtype={"unit_id": str})
