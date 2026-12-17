"""Hourly grid-cell mobility panel built from the registered 15-minute inflow HDF5.

The panel keeps every cell of the registered inflow subset as its own unit (no district aggregation):

* ``values[t, i]``: persons entering cell ``i`` during hour ``t`` (sum of four 15-minute counts);
  ``NaN`` when any 15-minute value of that cell-hour is negative or non-finite (no imputation).
* ``valid_hour[t]``: the registry's city-wide active-grid gate (each 15-minute step >= 50% of cells active,
  hourly mean >= 80%) passed and the hour is outside every registered excluded interval.

Panels can be coarsened to ``k x k`` lattice blocks (1 km, 2 km, ...) so the spatial unit is a parameter.
Panels hold internal-use data and are written under ``outputs/`` (git-ignored), never into the source tree.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, Optional

import h5py
import numpy as np
import pandas as pd

from urban_resilience.core.cells import load_grid_cells
from urban_resilience.core.panel import GridPanel, _as_local

NS_PER_MINUTE = 60_000_000_000


def build_inflow_panel(
    h5_path: Path | str,
    hdf_group: str,
    coordinates_path: Path | str,
    timezone_name: str = "Asia/Shanghai",
    district_weights_path: Optional[Path | str] = None,
    min_step_active_ratio: float = 0.5,
    min_hourly_active_ratio: float = 0.8,
    excluded_intervals: Iterable[Dict[str, str]] = (),
    chunk_hours: int = 168,
    source_sha256: Optional[str] = None,
) -> GridPanel:
    """Streams a pandas-fixed-format HDF5 inflow table (rows = 15-minute steps, columns = cells) to hourly."""
    excluded_intervals = list(excluded_intervals)
    with h5py.File(h5_path, "r") as handle:
        index = handle[f"{hdf_group}/axis1"][:]
        geoids = [item.decode() for item in handle[f"{hdf_group}/axis0"][:]]
        data = handle[f"{hdf_group}/block0_values"]
        steps = np.diff(index)
        resolution = int(np.median(steps) // NS_PER_MINUTE)
        if 60 % resolution or not np.all(steps == resolution * NS_PER_MINUTE):
            raise ValueError(f"{h5_path}: timestamps are not a contiguous {resolution}-minute series")
        per_hour = 60 // resolution
        local = pd.DatetimeIndex(index).tz_localize(timezone_name)  # stored as naive local clock time
        first = int(np.argmax((local.minute == 0)))
        hours = (len(index) - first) // per_hour
        values = np.empty((hours, len(geoids)), dtype=np.float32)
        valid_hour = np.empty(hours, dtype=bool)
        invalid_cell_hours = 0
        for h0 in range(0, hours, chunk_hours):
            h1 = min(hours, h0 + chunk_hours)
            raw = data[first + h0 * per_hour : first + h1 * per_hour].astype(np.float64)
            invalid = ~np.isfinite(raw) | (raw < 0)
            step_active = ((~invalid) & (raw != 0)).mean(axis=1).reshape(h1 - h0, per_hour)
            valid_hour[h0:h1] = (step_active >= min_step_active_ratio).all(axis=1) & (
                step_active.mean(axis=1) >= min_hourly_active_ratio
            )
            raw[invalid] = np.nan
            hourly = raw.reshape(h1 - h0, per_hour, len(geoids)).sum(axis=1)  # NaN propagates per cell-hour
            invalid_cell_hours += int(np.isnan(hourly).sum())
            values[h0:h1] = hourly
    timestamps = local[first::per_hour][:hours]
    for interval in excluded_intervals:
        lo, hi = _as_local(interval["start"], timestamps.tz), _as_local(interval["end"], timestamps.tz)
        valid_hour &= ~((timestamps >= lo) & (timestamps <= hi))
    cells = load_grid_cells(coordinates_path, district_weights_path, cell_ids=geoids)
    metadata = {
        "source": str(Path(h5_path).name),
        "source_sha256": source_sha256,
        "source_resolution_minutes": resolution,
        "quality_gate": {
            "min_step_active_ratio": min_step_active_ratio,
            "min_hourly_active_ratio": min_hourly_active_ratio,
            "excluded_intervals": list(excluded_intervals),
            "cell_hour_invalid_rule": "any negative or non-finite 15-minute value -> NaN, no imputation",
        },
        "valid_hours": int(valid_hour.sum()),
        "invalid_cell_hours": invalid_cell_hours,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "data_use": "internal research use only; do not commit or redistribute",
    }
    return GridPanel(timestamps, values, valid_hour, cells, 500, metadata)
