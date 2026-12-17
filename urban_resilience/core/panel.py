"""The hourly mobility panel type shared by every layer (``values`` T x N, ``valid_hour``, ``cells``).

Building a panel from the raw Gaode files lives in :mod:`urban_resilience.grid.panel`; this module holds only the
type, its block aggregation and its on-disk format, so the data layer can load panels without importing the science
code.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from scipy import sparse

from urban_resilience.core.cells import block_ids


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
