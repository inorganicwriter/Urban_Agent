"""Expanded-coverage grid panel from the full raw inflow file (decision 4B, 2026-11-21).

The registered ``top10p`` subset is the 10% most active cells of ``gaode_inflow_final.h5`` (identical values on
shared cells). This module widens coverage with *observed* data:

1. **Unit selection** (activity, never outcomes): cells whose median daily inflow on complete days is >= the
   threshold (default 300 persons) are kept at 500 m. Remaining active cells are merged, among themselves, into
   1 km and then 2 km lattice blocks when the block reaches the threshold (adaptive resolution); the rest are
   dropped. Units are disjoint sets of cells and carry ``unit_scale_m``.
2. **Cleaning**: only timestamps on the regular 15-minute grid inside the study period are used; negative or
   non-finite values become missing; missing steps (absent rows) are missing.
3. **Imputation** (explicitly allowed by the research lead): per cell, interior gaps of at most ``max_gap_steps``
   15-minute steps are filled by linear interpolation in time. Longer gaps stay missing. Spatial interpolation
   of low counts is never done: zeros in sparse cells are real low counts. ``imputed_steps[t, u]`` records how
   many of the hour's 15-minute values were imputed across the unit's cells.
4. **Hour validity**: the registry's active-grid gate evaluated on the ``top10p`` cells (raw values, before
   imputation), plus registry excluded intervals, so hour validity matches the main panel.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from urban_resilience.grid.cells import load_grid_cells
from urban_resilience.grid.panel import NS_PER_MINUTE, GridPanel, _as_local

STEP_NS = 15 * NS_PER_MINUTE
DEFAULT_START = "2023-09-01"  # 2023-06..08 of the raw file is empty
DEFAULT_END = "2024-07-11"


@dataclass
class RawInflowFile:
    """Column-block layout of the pandas fixed-format raw file (values split across two blocks)."""

    path: Path
    group: str = "df"

    def open(self):
        handle = h5py.File(self.path, "r")
        blocks = sorted(k for k in handle[self.group].keys() if k.endswith("_values"))
        ids: List[str] = []
        datasets = []
        for name in blocks:
            items = handle[f"{self.group}/{name.replace('_values', '_items')}"][:]
            ids.extend(item.decode() for item in items)
            datasets.append(handle[f"{self.group}/{name}"])
        return handle, handle[f"{self.group}/axis1"][:], ids, datasets


def _regular_rows(index: np.ndarray, start: pd.Timestamp, end: pd.Timestamp) -> np.ndarray:
    """Source row for each regular 15-minute step in [start, end); -1 where the step is absent."""
    lo, hi = pd.Timestamp(start).value, pd.Timestamp(end).value
    steps = (hi - lo) // STEP_NS
    rows = np.full(steps, -1, dtype=np.int64)
    keep = (index >= lo) & (index < hi) & ((index - lo) % STEP_NS == 0)
    positions = (index[keep] - lo) // STEP_NS
    source = np.flatnonzero(keep)
    first = ~pd.Series(positions).duplicated().to_numpy()  # keep the first copy of duplicated timestamps
    rows[positions[first]] = source[first]
    return rows


def _read_rows(datasets: Sequence[Any], rows: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """Values (len(rows), len(columns)) for source rows (-1 -> NaN row) over global column indices."""
    out = np.full((len(rows), len(columns)), np.nan)
    present = rows >= 0
    if not present.any():
        return out
    r0, r1 = rows[present].min(), rows[present].max() + 1
    offsets = np.cumsum([0] + [d.shape[1] for d in datasets])
    for b, data in enumerate(datasets):
        in_block = (columns >= offsets[b]) & (columns < offsets[b + 1])
        if not in_block.any():
            continue
        block = data[r0:r1][:, columns[in_block] - offsets[b]]
        out[np.ix_(np.flatnonzero(present), np.flatnonzero(in_block))] = block[rows[present] - r0]
    return out


def fill_short_gaps(values: np.ndarray, max_gap: int) -> np.ndarray:
    """Linear interpolation along axis 0 of interior NaN runs whose *total* length is <= ``max_gap``.

    ``DataFrame.interpolate(limit=k)`` would also fill the first k steps of longer gaps; this does not.
    Runs touching either end of the array are left missing (not interior).
    """
    missing = np.isnan(values)
    if not missing.any():
        return values.copy()
    steps, cols = values.shape
    group = np.cumsum(~missing, axis=0)  # NaN runs share the id of the preceding valid step
    keys = group * cols + np.arange(cols)[None, :]
    run_length = np.zeros_like(keys)
    counts = np.bincount(keys[missing], minlength=int(keys.max()) + 1)
    run_length[missing] = counts[keys[missing]]
    interpolated = pd.DataFrame(values).interpolate(axis=0, limit_area="inside").to_numpy()
    allowed = missing & (run_length <= max_gap)
    out = values.copy()
    out[allowed] = interpolated[allowed]
    return out


def scan_daily_medians(raw: RawInflowFile, start: str = DEFAULT_START, end: str = DEFAULT_END) -> pd.DataFrame:
    """Per-cell median daily inflow over days with all 96 rows present and the cell's own values valid.

    Activity-based selection statistic computed over the whole study period; it never looks at event outcomes.
    """
    handle, index, ids, datasets = raw.open()
    try:
        rows = _regular_rows(index, pd.Timestamp(start), pd.Timestamp(end))
        days = len(rows) // 96
        totals = np.full((days, len(ids)), np.nan, dtype=np.float32)
        all_columns = np.arange(len(ids))
        for d in range(days):
            day_rows = rows[d * 96 : (d + 1) * 96]
            if (day_rows < 0).any():
                continue
            values = _read_rows(datasets, day_rows, all_columns)
            bad = (~np.isfinite(values) | (values < 0)).any(axis=0)  # per cell: any invalid step that day
            day_total = np.nansum(np.where(values < 0, np.nan, values), axis=0)
            day_total[bad] = np.nan
            totals[d] = day_total
    finally:
        handle.close()
    present = np.isfinite(totals).any(axis=1)  # days whose 96 rows all exist
    with np.errstate(all="ignore"):
        median = np.nanmedian(totals[present], axis=0)
    return pd.DataFrame(
        {"median_daily": median, "valid_days": np.isfinite(totals[present]).sum(axis=0)},
        index=pd.Index(ids, name="cell_id"),
    ).assign(complete_days=int(present.sum()))


def select_units(
    medians: pd.Series,
    cells: pd.DataFrame,
    threshold: float = 300.0,
    block_factors: Iterable[int] = (2, 4),
) -> pd.DataFrame:
    """Membership table ``cell_id -> unit_id, unit_scale_m`` with adaptive blocks for sparse cells."""
    medians = medians.reindex(cells.index)
    fine = medians >= threshold
    rows = [pd.DataFrame({"cell_id": cells.index[fine], "unit_id": cells.index[fine], "unit_scale_m": 500})]
    remaining = cells.index[(~fine) & (medians > 0)]
    for factor in block_factors:
        if not len(remaining):
            break
        sub = cells.loc[remaining]
        block = f"{500 * factor}m_" + (sub["col"] // factor).astype(str) + "_" + (sub["row"] // factor).astype(str)
        block_total = medians.loc[remaining].groupby(block.to_numpy()).sum()
        accepted = set(block_total.index[block_total >= threshold])
        take = block.isin(accepted).to_numpy()
        rows.append(
            pd.DataFrame(
                {
                    "cell_id": remaining[take],
                    "unit_id": block.to_numpy()[take],
                    "unit_scale_m": 500 * factor,
                }
            )
        )
        remaining = remaining[~take]
    membership = pd.concat(rows, ignore_index=True)
    membership["median_daily"] = medians.reindex(membership["cell_id"]).to_numpy()
    return membership


def build_expanded_panel(
    raw: RawInflowFile,
    coordinates_path: Path | str,
    membership: pd.DataFrame,
    gate_cell_ids: Sequence[str],
    start: str = DEFAULT_START,
    end: str = DEFAULT_END,
    timezone_name: str = "Asia/Shanghai",
    district_weights_path: Optional[Path | str] = None,
    min_step_active_ratio: float = 0.5,
    min_hourly_active_ratio: float = 0.8,
    excluded_intervals: Iterable[Dict[str, str]] = (),
    max_gap_steps: int = 4,
    chunk_days: int = 7,
) -> tuple[GridPanel, np.ndarray]:
    """Streams the raw file into an hourly unit panel; returns the panel and ``imputed_steps`` (T, U) uint8."""
    excluded_intervals = list(excluded_intervals)
    handle, index, ids, datasets = raw.open()
    position = {cid: k for k, cid in enumerate(ids)}
    member_cells = membership["cell_id"].to_numpy()
    member_cols = np.array([position[c] for c in member_cells])
    unit_codes, unit_index = np.unique(membership["unit_id"].to_numpy(), return_inverse=True)
    to_units = sparse.csr_matrix(
        (np.ones(len(member_cells)), (np.arange(len(member_cells)), unit_index)),
        shape=(len(member_cells), len(unit_codes)),
    )
    gate_cols = np.array([position[c] for c in gate_cell_ids if c in position])
    rows = _regular_rows(index, pd.Timestamp(start), pd.Timestamp(end))
    hours = len(rows) // 4
    values = np.empty((hours, len(unit_codes)), dtype=np.float32)
    imputed = np.zeros((hours, len(unit_codes)), dtype=np.uint8)
    valid_hour = np.zeros(hours, dtype=bool)
    stats = {"missing_steps": int((rows < 0).sum()), "invalid_cell_steps": 0, "imputed_cell_steps": 0}
    pad = max_gap_steps
    step_hours = chunk_days * 24
    try:
        for h0 in range(0, hours, step_hours):
            h1 = min(hours, h0 + step_hours)
            s0, s1 = h0 * 4, h1 * 4
            lo, hi = max(0, s0 - pad), min(len(rows), s1 + pad)
            raw_vals = _read_rows(datasets, rows[lo:hi], member_cols)
            invalid = ~np.isfinite(raw_vals) | (raw_vals < 0)
            stats["invalid_cell_steps"] += int(invalid[s0 - lo : s1 - lo].sum())
            raw_vals[invalid] = np.nan
            filled = fill_short_gaps(raw_vals, max_gap_steps)
            core = slice(s0 - lo, s1 - lo)
            was_missing = np.isnan(raw_vals[core]) & np.isfinite(filled[core])
            stats["imputed_cell_steps"] += int(was_missing.sum())
            cell_hourly = filled[core].reshape(h1 - h0, 4, -1)
            unit_sum = np.asarray((to_units.T @ np.nan_to_num(cell_hourly, nan=0.0).sum(axis=1).T).T, dtype=np.float64)
            any_nan = np.isnan(cell_hourly).any(axis=1).astype(np.float64)  # (H, cells)
            unit_nan = np.asarray((to_units.T @ any_nan.T).T) > 0
            unit_sum[unit_nan] = np.nan
            values[h0:h1] = unit_sum
            imputed_cells = was_missing.reshape(h1 - h0, 4, -1).sum(axis=1).astype(np.float64)
            imputed[h0:h1] = np.minimum(255, np.asarray((to_units.T @ imputed_cells.T).T)).astype(np.uint8)
            # hour validity from raw (pre-imputation) gate cells, identical rule to the main panel
            gate = _read_rows(datasets, rows[s0:s1], gate_cols)
            gate_bad = ~np.isfinite(gate) | (gate < 0)
            active = ((~gate_bad) & (gate != 0)).mean(axis=1).reshape(h1 - h0, 4)
            present = (rows[s0:s1] >= 0).reshape(h1 - h0, 4).all(axis=1)
            valid_hour[h0:h1] = (
                present
                & (active >= min_step_active_ratio).all(axis=1)
                & (active.mean(axis=1) >= min_hourly_active_ratio)
            )
    finally:
        handle.close()
    timestamps = pd.date_range(pd.Timestamp(start).tz_localize(timezone_name), periods=hours, freq="h")
    for interval in excluded_intervals:
        lo_t, hi_t = _as_local(interval["start"], timestamps.tz), _as_local(interval["end"], timestamps.tz)
        valid_hour &= ~((timestamps >= lo_t) & (timestamps <= hi_t))
    cells = load_grid_cells(coordinates_path, district_weights_path, cell_ids=member_cells)
    frame = cells.assign(unit_id=membership["unit_id"].to_numpy(), unit_scale_m=membership["unit_scale_m"].to_numpy())
    agg = {
        "longitude": ("longitude", "mean"),
        "latitude": ("latitude", "mean"),
        "x_km": ("x_km", "mean"),
        "y_km": ("y_km", "mean"),
        "col": ("col", "min"),
        "row": ("row", "min"),
        "member_count": ("longitude", "size"),
        "unit_scale_m": ("unit_scale_m", "first"),
    }
    unit_cells = frame.groupby("unit_id").agg(**agg).reindex(unit_codes)
    if "district" in frame:
        unit_cells["district"] = (
            frame.groupby("unit_id")["district"]
            .agg(lambda s: s.mode().iat[0] if s.notna().any() else None)
            .reindex(unit_codes)
        )
    metadata = {
        "source": raw.path.name,
        "coverage": "expanded: cells >= threshold at 500 m plus adaptive 1 km / 2 km blocks of sparser cells",
        "units_by_scale": unit_cells["unit_scale_m"].value_counts().sort_index().to_dict(),
        "imputation": f"linear in time, interior gaps <= {max_gap_steps} x 15 min, per cell; spatial imputation never",
        "quality_gate": {
            "gate_cells": "registered top10p cells, raw values before imputation",
            "min_step_active_ratio": min_step_active_ratio,
            "min_hourly_active_ratio": min_hourly_active_ratio,
            "excluded_intervals": excluded_intervals,
        },
        **stats,
        "valid_hours": int(valid_hour.sum()),
        "built_at": datetime.now(timezone.utc).isoformat(),
        "data_use": "internal research use only; do not commit or redistribute",
    }
    panel = GridPanel(timestamps, values, valid_hour, unit_cells, 500, metadata)
    return panel, imputed


def save_expanded(panel: GridPanel, imputed: np.ndarray, membership: pd.DataFrame, directory: Path | str) -> Path:
    directory = Path(directory)
    panel.save(directory)
    np.save(directory / "imputed_steps.npy", imputed)
    membership.to_csv(directory / "membership.csv", index=False)
    return directory


def build_beijing_expanded_panel(
    output_dir: Optional[Path | str] = None, threshold: float = 300.0, medians_cache: Optional[Path | str] = None
) -> Dict[str, Any]:
    from urban_resilience.config import ProjectPaths
    from urban_resilience.data.beijing_loader import BeijingSpatialDataLoader

    loader = BeijingSpatialDataLoader()
    registry, root = loader.load_registry(), loader.root
    sources = json.loads(
        (ProjectPaths.DATA_DIR / "AI_Resilience" / "beijing_mobility_sources.json").read_text(encoding="utf-8")
    )
    raw = RawInflowFile(root / sources["sources"]["inflow_final_raw"]["path"])
    output_dir = Path(output_dir or ProjectPaths.OUTPUTS_DIR / "grid" / "expanded_500m")
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = Path(medians_cache or output_dir / "daily_medians.csv")
    if cache.is_file():
        medians = pd.read_csv(cache, index_col="cell_id", dtype={"cell_id": str})
    else:
        medians = scan_daily_medians(raw)
        medians.to_csv(cache)
    coords_path = root / registry["files"]["coordinates"]["path"]
    all_cells = load_grid_cells(coords_path)
    known = medians.index.intersection(all_cells.index)
    membership = select_units(medians.loc[known, "median_daily"], all_cells.loc[known], threshold)
    with h5py.File(root / registry["files"]["inflow"]["path"], "r") as handle:
        gate_ids = [item.decode() for item in handle[f"{registry['files']['inflow']['hdf_group']}/axis0"][:]]
    gate = registry["quality_gate"]
    panel, imputed = build_expanded_panel(
        raw,
        coords_path,
        membership,
        gate_ids,
        timezone_name=registry["timestamp_timezone"],
        district_weights_path=ProjectPaths.DATA_DIR / "beijing_context" / "grid_to_district_weights.csv",
        min_step_active_ratio=float(gate.get("minimum_timestep_active_grid_ratio", 0.5)),
        min_hourly_active_ratio=float(gate.get("minimum_hourly_active_grid_ratio", 0.8)),
        excluded_intervals=gate.get("excluded_intervals", []),
    )
    panel.metadata.update(
        {
            "threshold_median_daily": threshold,
            "cells_without_coordinates_dropped": int(len(medians) - len(known)),
            "complete_days_for_selection": int(medians["complete_days"].iloc[0]),
        }
    )
    save_expanded(panel, imputed, membership, output_dir)
    return panel.metadata
