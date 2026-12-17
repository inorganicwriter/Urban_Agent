"""Placebo-calibrated measurement of loss, recovery, response curves and their dependence on scale (addendum 13).

The original research questions were how much a place loses, how fast and how far it recovers, what the response
curve looks like, and whether finer resolution adds information. The pre-registered tests cover the first; this
module puts the other three through the same placebo calibration. It is exploratory, needs no LLM and runs after the
test run on the same panels; it reuses the frozen response code (``response.compute_response``, ``placebo_specs``,
``placebo_test``) and changes none of it.

* **Recovery** (``recovery_hours``, ``rel_recovery_hours``, ``recovery_level``, ``tau``): each unit's event value is
  standardised against the same metric on placebo windows (same clock time, same dominant day type), with the
  recovery tolerance of the targets (the unit's ordinary-day noise band, at least 5%). As in E1, the share of units
  with z > 2 at the event is compared with the leave-one-out shares of the placebos; a metric is *identifiable* when
  the event share exceeds their 95th percentile. Orientation: longer recovery, lower recovery level and slower decay
  count as worse.
* **Response curve**: the citywide deficit curve (volume-weighted median over units) of the event against the band of
  the placebo curves. Reported: hours above the band's 95th percentile, the excess area above it, and the city
  recovery hour (first hour after the trough from which the curve stays inside the band for three hours). Hours and
  area are ranked among leave-one-out placebo values; events are combined with Fisher's method.
* **Scale**: the panel is summed into 2 km and 4 km lattice blocks and into districts, and E1 (loss metrics), the
  city-level z and the recovery shares are recomputed at each level. ``neighbour_gain`` uses a fixed 2 km radius and is
  not comparable across levels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, Optional, Sequence
import warnings

import numpy as np
import pandas as pd
from scipy import sparse

from urban_resilience.config import ProjectPaths
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import (
    EventSpec,
    _metrics,
    _rolling_sum,
    compute_response,
    placebo_specs,
    placebo_test,
)

MEASUREMENT_DIR = ProjectPaths.OUTPUTS_DIR / "grid" / "measurement"
RECOVERY = {"recovery_hours": 1.0, "rel_recovery_hours": 1.0, "recovery_level": -1.0, "tau": 1.0}  # +1: higher = worse
LOSS = ("shock_loss", "cumulative_loss", "rel_shock_loss", "rebound_gain", "neighbour_gain")
NOISE_BAND_SD = 2.0  # as in targets.build_event_targets
MIN_EXPECTED = 5.0  # compute_response default
RECOVERY_RUN = 3
LEVELS = ("1x", "2x", "4x", "district")


# ---------------------------------------------------------------------------------------------------------------
# panels at coarser levels
# ---------------------------------------------------------------------------------------------------------------


def _sum_groups(panel: GridPanel, groups: np.ndarray, cells: pd.DataFrame, scale_m: int, label: str) -> GridPanel:
    """Sums panel columns by group code (strict: a group-hour is NaN if any member is NaN)."""
    codes, index = np.unique(groups, return_inverse=True)
    values = np.asarray(panel.values, dtype=np.float64)
    member = sparse.csr_matrix((np.ones(len(index)), (np.arange(len(index)), index)), shape=(len(index), len(codes)))
    out = np.asarray(member.T @ np.nan_to_num(values, nan=0.0).T).T
    nan_cells = np.isnan(values)
    if nan_cells.any():
        for g in np.unique(index[nan_cells.any(axis=0)]):
            out[:, g][nan_cells[:, index == g].any(axis=1)] = np.nan
    meta = dict(panel.metadata, aggregated_from_scale_m=panel.scale_m, level=label)
    return GridPanel(panel.timestamps, out.astype(np.float32), panel.valid_hour.copy(), cells, scale_m, meta)


def coarsen(panel: GridPanel, factor: int) -> GridPanel:
    """Sums lattice cells into ``factor x factor`` blocks (by ``col``/``row``); any native scale."""
    if factor == 1:
        return panel
    cells = panel.cells
    keys = (cells["col"].to_numpy() // factor).astype(int) * 100_000 + (cells["row"].to_numpy() // factor).astype(int)
    frame = cells.assign(block=keys)
    agg = frame.groupby("block").agg(
        longitude=("longitude", "mean"),
        latitude=("latitude", "mean"),
        x_km=("x_km", "mean"),
        y_km=("y_km", "mean"),
        member_count=("longitude", "size"),
    )
    if "district" in frame:
        agg["district"] = frame.groupby("block")["district"].agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
    scale = panel.scale_m * factor
    agg.index = [f"{scale}m_{k // 100_000}_{k % 100_000}" for k in agg.index]
    agg.index.name = "unit_id"
    return _sum_groups(panel, keys, agg, scale, f"{factor}x")


def by_district(panel: GridPanel) -> GridPanel:
    """Sums cells into districts (cells without a district are dropped)."""
    keep = panel.cells["district"].notna().to_numpy()
    sub = GridPanel(
        panel.timestamps,
        np.asarray(panel.values)[:, keep],
        panel.valid_hour,
        panel.cells[keep],
        panel.scale_m,
        panel.metadata,
    )
    agg = sub.cells.groupby("district").agg(
        longitude=("longitude", "mean"),
        latitude=("latitude", "mean"),
        x_km=("x_km", "mean"),
        y_km=("y_km", "mean"),
        member_count=("longitude", "size"),
    )
    agg["district"] = agg.index
    agg.index.name = "unit_id"
    return _sum_groups(sub, sub.cells["district"].to_numpy(), agg, 0, "district")


def level_panel(panel: GridPanel, level: str) -> GridPanel:
    return by_district(panel) if level == "district" else coarsen(panel, int(level[:-1]))


# ---------------------------------------------------------------------------------------------------------------
# recovery and curves against placebos
# ---------------------------------------------------------------------------------------------------------------


def _ratio(result) -> np.ndarray:
    obs, exp = _rolling_sum(result.observed), _rolling_sum(result.expected)
    with np.errstate(all="ignore"):
        return np.where(exp >= MIN_EXPECTED, obs / exp, np.nan)


def _recovery_metrics(result, tol: np.ndarray, rel_tol: np.ndarray) -> Dict[str, np.ndarray]:
    ratio = _ratio(result)
    out = _metrics(result.deficit, ratio, result.spec, "", tol, RECOVERY_RUN)
    out.update(_metrics(result.relative_deficit, ratio, result.spec, "rel_", rel_tol, RECOVERY_RUN))
    return {m: np.asarray(out[m], dtype=float) for m in RECOVERY}


def _z(value: np.ndarray, stack: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore", RuntimeWarning)
        mean, sd = np.nanmean(stack, axis=0), np.nanstd(stack, axis=0, ddof=1)
        return (value - mean) / np.where(sd > 0, sd, np.nan)


def _share(z: np.ndarray) -> float:
    ok = np.isfinite(z)
    return float(np.mean(z[ok] > 2.0)) if ok.any() else float("nan")


def share_test(value: np.ndarray, stack: np.ndarray, sign: float = 1.0) -> Dict[str, Any]:
    """E1 rule: share of units with z > 2 at the event vs leave-one-out placebo shares (95th percentile)."""
    value, stack = sign * np.asarray(value, float), sign * np.asarray(stack, float)
    loo = [_share(_z(stack[k], np.delete(stack, k, axis=0))) for k in range(len(stack))]
    event = _share(_z(value, stack))
    p95 = float(np.nanpercentile(loo, 95)) if np.isfinite(loo).any() else float("nan")
    return {"event": event, "placebo_p95": p95, "identifiable": bool(np.isfinite(event) and event > p95)}


def curve_summary(event: np.ndarray, placebos: np.ndarray, pre_hours: int, run: int = RECOVERY_RUN) -> Dict[str, Any]:
    """Citywide deficit curve of the event against the placebo band (post-onset hours only)."""
    post = slice(pre_hours, None)
    ev, band = event[post], np.nanpercentile(placebos[:, post], 95, axis=0)
    above = np.isfinite(ev) & np.isfinite(band) & (ev > band)
    trough = int(np.nanargmax(np.where(np.isfinite(ev), ev, -np.inf))) if np.isfinite(ev).any() else 0
    inside = ~above[trough:]
    recovery, streak = None, 0
    for k, flag in enumerate(inside):
        streak = streak + 1 if flag else 0
        if streak >= run:
            recovery = trough + k - run + 1
            break
    return {
        "hours_above_band": int(above.sum()),
        "excess_area": float(np.nansum(np.clip(ev - band, 0, None))),
        "peak_deficit": float(np.nanmax(ev)) if np.isfinite(ev).any() else float("nan"),
        "trough_hour": trough,
        "city_recovery_hour": recovery,
        "censored": recovery is None,
    }


def curve_test(event: np.ndarray, placebos: np.ndarray, pre_hours: int) -> Dict[str, Any]:
    """``curve_summary`` plus its placebo null: ordinary days also leave a 95% band now and then, so each placebo curve
    is scored against the band of the others. ``p_*`` = (1 + placebos at least as extreme) / (1 + placebos); its floor
    is 1 / (1 + placebos), so a single event with few placebos cannot reach 0.05."""
    out = curve_summary(event, placebos, pre_hours)
    null = [curve_summary(placebos[k], np.delete(placebos, k, axis=0), pre_hours) for k in range(len(placebos))]
    for key, label in (("hours_above_band", "hours"), ("excess_area", "area")):
        values = [n[key] for n in null]
        out[f"placebo_{label}"] = values
        out[f"p_{label}"] = (1 + sum(v >= out[key] for v in values)) / (1 + len(values))
    return out


def measure_event(
    panel: GridPanel,
    spec: EventSpec,
    exclude: Iterable[pd.Timestamp],
    max_weeks: int = 16,
    with_loss: bool = False,
) -> Dict[str, Any]:
    """Recovery shares and the city curve for one event on one panel (optionally also E1 loss shares and city z)."""
    own = {pd.Timestamp(d) for d in spec.window(spec.onset.tz).date}
    event_exclude = set(pd.Timestamp(d) for d in exclude) | own
    exclude_dates = {pd.Timestamp(d).date() for d in event_exclude} | set(spec.window(panel.timestamps.tz).date)
    event = compute_response(panel, spec, exclude_dates=event_exclude)
    results = []
    for placebo in placebo_specs(panel, spec, exclude_dates, max_weeks):
        r = compute_response(panel, placebo, exclude_dates=exclude_dates)
        if np.isfinite(r.metrics["drop"].to_numpy()).mean() >= 0.5:  # as placebo_test
            results.append(r)
    out: Dict[str, Any] = {"units": len(panel.cells), "placebos": len(results)}
    if len(results) < 3:
        return {**out, "status": "insufficient_placebos"}
    after = slice(spec.pre_hours, None)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # unsupported units or boundary hours can be all-NaN
        tol = np.fmax(0.05, NOISE_BAND_SD * np.nanstd(np.vstack([r.deficit[after] for r in results]), axis=0))
        rel = np.fmax(0.05, NOISE_BAND_SD * np.nanstd(np.vstack([r.relative_deficit[after] for r in results]), axis=0))
        keep = event.metrics["identifiable"].to_numpy(bool)
        ev = _recovery_metrics(event, tol, rel)
        null = [_recovery_metrics(r, tol, rel) for r in results]
        out["recovery"] = {
            m: {
                **share_test(ev[m][keep], np.vstack([n[m] for n in null])[:, keep], sign),
                "event_median": float(np.nanmedian(ev[m][keep])) if keep.any() else float("nan"),
                "placebo_median": float(np.nanmedian(np.vstack([n[m] for n in null])[:, keep])) if keep.any() else None,
            }
            for m, sign in RECOVERY.items()
        }
        curves = np.vstack([r.city_deficit for r in results])
        out["curve"] = curve_test(event.city_deficit, curves, spec.pre_hours)
        out["curve_series"] = {
            "hours_from_onset": event.hours_from_onset.tolist(),
            "event": event.city_deficit.tolist(),
            "placebo_p05": np.nanpercentile(curves, 5, axis=0).tolist(),
            "placebo_median": np.nanmedian(curves, axis=0).tolist(),
            "placebo_p95": np.nanpercentile(curves, 95, axis=0).tolist(),
        }
    if with_loss:
        summary = placebo_test(panel, spec, event, exclude_dates=event_exclude, max_weeks=max_weeks)
        out["city_shock_loss_z"] = summary.get("city_shock_loss_z")
        if summary.get("status") == "ok":
            out["loss"] = {
                m: {
                    "event": summary[f"{m}_share_z2_event"],
                    "placebo_p95": float(np.nanpercentile(summary[f"{m}_share_z2_placebo"], 95)),
                }
                for m in LOSS
            }
            for v in out["loss"].values():
                v["identifiable"] = bool(np.isfinite(v["event"]) and v["event"] > v["placebo_p95"])
    out["status"] = "ok"
    return out


# ---------------------------------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------------------------------


def baseline_exclusions(panel: GridPanel, bundle=None) -> set:
    """Dates kept out of every label baseline, as in ``targets.run_phase2``: wet days (from the rainfall product of
    each registered event's period, not only the panel's first year) and every registered event window, plus
    holidays padded by one day. ``panel`` is kept for the call signature."""
    from urban_resilience.data import default_beijing_bundle

    del panel
    data_bundle = bundle or default_beijing_bundle()
    blocked = data_bundle.blocked_dates(data_bundle.events.load_events(eligible_only=False))
    return set(pd.Timestamp(d) for d in blocked) | set(data_bundle.calendar.calendar_exclusions(holiday_pad_days=1))


def measurement_inputs(panel: GridPanel, spec: EventSpec, exclude: Iterable[pd.Timestamp]) -> str:
    """Fingerprint of what one ``measure_event`` result depends on: the event, the panel's units, hours and values,
    and the excluded dates. A cached result is reused only when it matches."""
    import hashlib

    from urban_resilience.grid.events import spec_to_dict

    digest = hashlib.sha256()
    meta = {
        "spec": spec_to_dict(spec),
        "units": [str(u) for u in panel.unit_ids],
        "hours": [str(panel.timestamps[0]), str(panel.timestamps[-1]), len(panel.timestamps)] if len(panel.timestamps)
        else [],
        "exclude": sorted(str(pd.Timestamp(d).date()) for d in exclude),
        "scale_m": panel.scale_m,
    }
    digest.update(json.dumps(meta, sort_keys=True, default=str).encode())
    digest.update(np.ascontiguousarray(panel.values, dtype=np.float32).tobytes())
    digest.update(np.ascontiguousarray(panel.valid_hour, dtype=bool).tobytes())
    return digest.hexdigest()


def run_measurement(
    event_ids: Sequence[str],
    out_dir: Path,
    panel: Optional[GridPanel] = None,
    levels: Sequence[str] = LEVELS,
    exclude: Optional[set] = None,
    specs: Optional[Dict[str, EventSpec]] = None,
    bundle=None,
) -> Dict[str, Any]:
    """Recovery, curves (native panel) and the scale table (every level) for the given events; writes JSON.

    Resumable per event and level: ``<out_dir>/<event>/<level>.json`` is reused when its recorded ``inputs``
    fingerprint (``measurement_inputs``) matches; a result computed from other inputs is recomputed. Files are written
    atomically, so an interrupted run never leaves a truncated result behind.
    """
    from urban_resilience.data import default_beijing_bundle
    from urban_resilience.fileio import write_text_atomic

    out_dir = Path(out_dir)
    data_bundle = bundle or default_beijing_bundle()
    panel = panel if panel is not None else data_bundle.load_panel("1000m")
    exclude = exclude if exclude is not None else baseline_exclusions(panel, bundle=data_bundle)
    specs = specs or {e.event_id: e for e in data_bundle.events.load_events(eligible_only=False)}
    panels = {level: level_panel(panel, level) for level in levels}
    report: Dict[str, Any] = {}
    for event_id in event_ids:
        report[event_id] = {}
        for level, p in panels.items():
            path = out_dir / event_id / f"{level}.json"
            inputs = measurement_inputs(p, specs[event_id], exclude)
            item = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
            if item is None or item.get("inputs") != inputs:
                item = measure_event(p, specs[event_id], exclude, with_loss=True)
                item["scale_m"] = p.scale_m
                item["inputs"] = inputs
                write_text_atomic(path, json.dumps(item, indent=1, default=float))
            report[event_id][level] = {k: v for k, v in item.items() if k not in ("curve_series", "inputs")}
    write_text_atomic(out_dir / "summary.json", json.dumps(report, indent=2, default=float))
    return report


def survival_by_level(report: Dict[str, Any], metrics: Sequence[str] = (*LOSS, *RECOVERY)) -> pd.DataFrame:
    """Events in which each metric is identifiable, per level (the scale row of the survival table)."""
    rows = []
    for level in LEVELS:
        for m in metrics:
            group = "recovery" if m in RECOVERY else "loss"
            flags = [
                item[level][group][m]["identifiable"]
                for item in report.values()
                if level in item and group in item[level] and m in item[level][group]
            ]
            rows.append({"level": level, "metric": m, "events": len(flags), "identifiable": int(sum(flags))})
    return pd.DataFrame(rows)
