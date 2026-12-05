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

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from urban_resilience.grid.cells import block_ids, load_grid_cells

NS_PER_MINUTE = 60_000_000_000


@dataclass
class GridPanel:
    timestamps: pd.DatetimeIndex  # hourly, tz-aware
    values: np.ndarray  # (T, N) float32
    valid_hour: np.ndarray  # (T,) bool
    cells: pd.DataFrame  # indexed by unit id, aligned with columns of ``values``
    scale_m: int = 500
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.values.shape != (len(self.timestamps), len(self.cells)):
            raise ValueError(f"values shape {self.values.shape} does not match timestamps x cells")
        if self.valid_hour.shape != (len(self.timestamps),):
            raise ValueError("valid_hour must have one flag per timestamp")

    @property
    def unit_ids(self) -> List[str]:
        return list(self.cells.index)

    def masked(self) -> np.ndarray:
        """Values with every hour that failed the city-wide quality gate set to NaN."""
        out = self.values.astype(np.float32, copy=True)
        out[~self.valid_hour] = np.nan
        return out

    def window(self, start: pd.Timestamp, hours: int) -> "GridPanel":
        start = _as_local(start, self.timestamps.tz)
        offset = self.timestamps.get_indexer([start])[0]
        if offset < 0 or offset + hours > len(self.timestamps):
            raise ValueError(f"Window {start} + {hours}h is outside the panel")
        sl = slice(offset, offset + hours)
        return GridPanel(
            self.timestamps[sl], self.values[sl], self.valid_hour[sl], self.cells, self.scale_m, dict(self.metadata)
        )

    def aggregate(self, factor: int) -> "GridPanel":
        """Sums cells into ``factor x factor`` lattice blocks.

        A block-hour is NaN if any member cell-hour is NaN (strict, no imputation). Blocks only contain cells
        present in the panel (the registered inflow subset), recorded in ``member_count``.
        """
        if factor == 1:
            return self
        if self.scale_m != 500:
            raise ValueError("Aggregate from the native 500 m panel")
        if "unit_scale_m" in self.cells and (self.cells["unit_scale_m"] != 500).any():
            raise ValueError("Adaptive (mixed-scale) panels cannot be re-blocked; rebuild from cells instead")
        groups = block_ids(self.cells, factor)
        codes, block_index = np.unique(groups.to_numpy(), return_inverse=True)
        n_blocks = len(codes)
        membership = sparse.csr_matrix(
            (np.ones(len(block_index)), (np.arange(len(block_index)), block_index)), shape=(len(block_index), n_blocks)
        )
        summed = np.asarray(membership.T @ np.nan_to_num(np.asarray(self.values, dtype=np.float64), nan=0.0).T).T
        any_nan = np.zeros((len(self.timestamps), n_blocks), dtype=bool)
        nan_cells = np.isnan(self.values)
        if nan_cells.any():
            for b in np.unique(block_index[nan_cells.any(axis=0)]):
                any_nan[:, b] = nan_cells[:, block_index == b].any(axis=1)
        summed[any_nan] = np.nan
        frame = self.cells.assign(block_id=groups.to_numpy())
        block_cells = (
            frame.groupby("block_id")
            .agg(
                longitude=("longitude", "mean"),
                latitude=("latitude", "mean"),
                x_km=("x_km", "mean"),
                y_km=("y_km", "mean"),
                col=("col", lambda s: int(s.min() // factor)),
                row=("row", lambda s: int(s.min() // factor)),
                member_count=("longitude", "size"),
            )
            .reindex(codes)
        )
        if "district" in frame:
            block_cells["district"] = (
                frame.groupby("block_id")["district"]
                .agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
                .reindex(codes)
            )
        meta = dict(self.metadata, aggregated_from_scale_m=self.scale_m, block_factor=factor)
        return GridPanel(
            self.timestamps, summed.astype(np.float32), self.valid_hour.copy(), block_cells, 500 * factor, meta
        )

    def save(self, directory: Path | str) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.save(directory / "values.npy", self.values.astype(np.float32))
        np.save(directory / "valid_hour.npy", self.valid_hour)
        self.cells.to_csv(directory / "cells.csv", index_label="unit_id")
        meta = dict(self.metadata)
        meta.update(
            {
                "scale_m": self.scale_m,
                "start": self.timestamps[0].isoformat(),
                "hours": len(self.timestamps),
                "timezone": str(self.timestamps.tz),
                "units": len(self.cells),
            }
        )
        (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return directory

    @classmethod
    def load(cls, directory: Path | str, mmap: bool = True) -> "GridPanel":
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        start = pd.Timestamp(meta["start"]).tz_convert(meta.get("timezone", "Asia/Shanghai"))
        timestamps = pd.date_range(start, periods=int(meta["hours"]), freq="h")
        values = np.load(directory / "values.npy", mmap_mode="r" if mmap else None)
        cells = pd.read_csv(directory / "cells.csv", index_col="unit_id", dtype={"unit_id": str})
        return cls(timestamps, values, np.load(directory / "valid_hour.npy"), cells, int(meta["scale_m"]), meta)


def _as_local(value: pd.Timestamp, tz: Any) -> pd.Timestamp:
    value = pd.Timestamp(value)
    return value.tz_localize(tz) if value.tzinfo is None else value.tz_convert(tz)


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
