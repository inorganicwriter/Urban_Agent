"""Builds the Beijing grid panels from the registered mobility sources and writes a quality report."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths
from urban_resilience.grid.od import build_od_panel
from urban_resilience.grid.panel import GridPanel, build_inflow_panel

DEFAULT_OUTPUT = ProjectPaths.OUTPUTS_DIR / "grid"
DEFAULT_SCALES = (500, 1000, 2000)


def registry_path() -> Path:
    """The Gaode mobility registry (``URBAN_BEIJING_REGISTRY`` overrides the default location)."""
    configured = os.environ.get("URBAN_BEIJING_REGISTRY")
    return Path(configured) if configured else ProjectPaths.DATA_DIR / "AI_Resilience" / "beijing_registry.json"


def load_registry() -> Dict[str, Any]:
    """Registry contents; file paths in it are relative to the registry's folder."""
    return json.loads(registry_path().read_text(encoding="utf-8"))


def _registry() -> Dict[str, Any]:
    return {"registry": load_registry(), "root": registry_path().parent}


def summarize_panel(panel: GridPanel) -> Dict[str, Any]:
    values = np.asarray(panel.values)
    valid = panel.valid_hour
    days = panel.timestamps.normalize()
    day_valid = {}
    for day in np.unique(days):
        mask = days == day
        day_valid[str(day.date())] = int(valid[mask].sum())
    full_days = sum(1 for count in day_valid.values() if count == 24)
    daily = np.nansum(values[valid], axis=0) / max(1, valid.sum()) * 24
    summary: Dict[str, Any] = {
        "scale_m": panel.scale_m,
        "units": len(panel.cells),
        "hours": len(panel.timestamps),
        "start": panel.timestamps[0].isoformat(),
        "end": panel.timestamps[-1].isoformat(),
        "valid_hours": int(valid.sum()),
        "days_with_24_valid_hours": full_days,
        "partially_valid_days": sum(1 for count in day_valid.values() if 0 < count < 24),
        "nan_share_in_valid_hours": float(np.isnan(values[valid]).mean()) if valid.any() else None,
        "mean_daily_inflow_quantiles": {str(q): float(np.nanquantile(daily, q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9)},
    }
    if "member_count" in panel.cells:
        summary["member_cells_per_unit_quantiles"] = {
            str(q): float(panel.cells["member_count"].quantile(q)) for q in (0.1, 0.5, 0.9)
        }
    if "district" in panel.cells:
        summary["units_per_district"] = panel.cells["district"].value_counts().sort_index().to_dict()
    return summary


def detect_weekday_level_shifts(
    panel: GridPanel,
    holiday_dates: Iterable[Any] = (),
    threshold: float = 0.75,
    min_run_days: int = 5,
) -> List[Dict[str, Any]]:
    """Flags runs of ordinary weekdays whose citywide total falls below ``threshold`` x the record's median weekday.

    Behavioural shocks are short and spatially uneven; multi-week, city-uniform drops are collection artifacts.
    Weekends and holidays inside a flagged run are reported as affected too, since the run spans them.
    The reference median assumes artifacts cover less than half of all weekdays.
    """
    holidays = {pd.Timestamp(d).date() for d in holiday_dates}
    hourly = pd.Series(np.nansum(np.asarray(panel.masked()), axis=1), index=panel.timestamps)
    hourly[~panel.valid_hour] = np.nan
    daily = hourly.resample("D").sum(min_count=24).dropna()
    weekday = daily[(daily.index.dayofweek < 5) & ~np.isin(daily.index.date, list(holidays))]
    if weekday.empty:
        return []
    reference = float(weekday.median())
    low = weekday / reference < threshold
    runs: List[Dict[str, Any]] = []
    run: List[pd.Timestamp] = []
    for day, flagged in low.items():
        if flagged:
            run.append(day)
            continue
        if len(run) >= min_run_days:
            runs.append(run)
        run = []
    if len(run) >= min_run_days:
        runs.append(run)
    return [
        {
            "start": r[0].isoformat(),
            "end": (r[-1] + pd.Timedelta(hours=23, minutes=59, seconds=59)).isoformat(),
            "weekdays_flagged": len(r),
            "median_ratio_to_reference": round(float((weekday.loc[r] / reference).median()), 3),
            "reference_weekday_total": reference,
            "rule": f"ordinary-weekday citywide total < {threshold} x record median weekday for >= {min_run_days} weekdays",
        }
        for r in runs
    ]


def build_beijing_grid_panels(
    output_root: Path | str = DEFAULT_OUTPUT,
    scales: Iterable[int] = DEFAULT_SCALES,
    with_od: bool = True,
) -> Dict[str, Any]:
    """Writes ``inflow_<scale>m/`` panels, ``od_500m/`` and ``quality_report.json`` under ``output_root``."""
    output_root = Path(output_root)
    info = _registry()
    registry, root = info["registry"], info["root"]
    inflow_file = registry["files"]["inflow"]
    gate = registry["quality_gate"]
    base = build_inflow_panel(
        root / inflow_file["path"],
        inflow_file["hdf_group"],
        root / registry["files"]["coordinates"]["path"],
        timezone_name=registry["timestamp_timezone"],
        district_weights_path=ProjectPaths.DATA_DIR / "beijing_context" / "grid_to_district_weights.csv",
        min_step_active_ratio=float(gate.get("minimum_timestep_active_grid_ratio", 0.5)),
        min_hourly_active_ratio=float(gate.get("minimum_hourly_active_grid_ratio", 0.8)),
        excluded_intervals=gate.get("excluded_intervals", []),
        source_sha256=inflow_file.get("sha256"),
    )
    base.metadata["dataset_id"] = registry.get("dataset_id")
    report: Dict[str, Any] = {"dataset_id": registry.get("dataset_id"), "panels": {}}
    for scale in sorted(set(scales)):
        if scale % 500:
            raise ValueError(f"Scale {scale} m is not a multiple of the 500 m lattice")
        panel = base.aggregate(scale // 500)
        panel.save(output_root / f"inflow_{scale}m")
        report["panels"][f"inflow_{scale}m"] = summarize_panel(panel)
    if with_od:
        od_file = registry["files"]["od"]
        od = build_od_panel(
            root / od_file["path"],
            od_file["hdf_group"],
            output_root / "od_500m",
            timezone_name=registry["timestamp_timezone"],
            source_sha256=od_file.get("sha256"),
        )
        od.save(output_root / "od_500m")
        derived = od.per_cell(base.unit_ids)
        np.savez_compressed(
            output_root / "od_500m" / "per_cell.npz",
            od_outflow=derived["od_outflow"],
            od_inflow=derived["od_inflow"],
            unit_ids=np.array(base.unit_ids),
        )
        report["od_500m"] = {
            "hours": len(od.timestamps),
            "start": od.timestamps[0].isoformat(),
            "end": od.timestamps[-1].isoformat(),
            "pairs": len(od.origins),
            "pairs_with_origin_in_inflow_cells": derived["pairs_with_origin_in_units"],
            "pairs_with_destination_in_inflow_cells": derived["pairs_with_destination_in_units"],
            "inflow_cells_with_any_od_outflow": int((derived["od_outflow"].sum(axis=0) > 0).sum()),
            "invalid_pair_hours": od.metadata["invalid_pair_hours"],
            "coverage_note": od.metadata["coverage_note"],
        }
    from urban_resilience.grid.baseline import load_holiday_dates

    holiday_path = ProjectPaths.DATA_DIR / "beijing_sources" / "holiday_calendar.json"
    holidays = load_holiday_dates(holiday_path) if holiday_path.is_file() else set()
    report["suspected_level_shifts"] = detect_weekday_level_shifts(base, holidays)
    report["suspected_level_shift_note"] = (
        "Not applied as exclusions; registry excluded_intervals are unchanged. Analyses must decide explicitly."
    )
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "quality_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def load_panel(scale_m: int = 500, output_root: Optional[Path | str] = None) -> GridPanel:
    return GridPanel.load(Path(output_root or DEFAULT_OUTPUT) / f"inflow_{scale_m}m")
