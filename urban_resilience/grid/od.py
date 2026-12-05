"""Hourly grid-level OD panel (second-order mobility) from the registered top-30k OD HDF5.

Flows stay at grid-pair level (no district aggregation). Per-cell outflow and OD-derived inflow are derived for
the cells of a :class:`~urban_resilience.grid.panel.GridPanel`. The OD table is a top-30k pair subset, so these
sums cover only the strongest pairs and are not complete cell totals; the metadata says so explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import h5py
import numpy as np
import pandas as pd
from scipy import sparse

from urban_resilience.grid.panel import NS_PER_MINUTE

OD_COVERAGE_NOTE = "top-30k OD pairs only: per-cell OD sums are partial, not complete cell totals"


@dataclass
class OdPanel:
    timestamps: pd.DatetimeIndex
    origins: List[str]
    destinations: List[str]
    flows: np.ndarray  # (T, P) float32, NaN for invalid pair-hours
    metadata: Dict[str, Any] = field(default_factory=dict)

    def per_cell(self, unit_ids: Sequence[str]) -> Dict[str, np.ndarray]:
        """Hourly OD outflow and OD inflow (T, N) for ``unit_ids``; pairs touching other cells are ignored."""
        position = {uid: k for k, uid in enumerate(unit_ids)}
        n, p = len(unit_ids), len(self.origins)
        o_idx = np.array([position.get(o, -1) for o in self.origins])
        d_idx = np.array([position.get(d, -1) for d in self.destinations])
        flows = np.nan_to_num(np.asarray(self.flows, dtype=np.float64), nan=0.0)

        def incidence(idx: np.ndarray) -> sparse.csr_matrix:
            keep = idx >= 0
            return sparse.csr_matrix((np.ones(keep.sum()), (np.arange(p)[keep], idx[keep])), shape=(p, n))

        return {
            "od_outflow": np.asarray(flows @ incidence(o_idx), dtype=np.float32),
            "od_inflow": np.asarray(flows @ incidence(d_idx), dtype=np.float32),
            "pairs_with_origin_in_units": int((o_idx >= 0).sum()),
            "pairs_with_destination_in_units": int((d_idx >= 0).sum()),
        }

    def save(self, directory: Path | str) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        if not (isinstance(self.flows, np.memmap) and Path(self.flows.filename) == directory / "flows.npy"):
            np.save(directory / "flows.npy", np.asarray(self.flows, dtype=np.float32))
        pd.DataFrame({"origin": self.origins, "destination": self.destinations}).to_csv(
            directory / "pairs.csv", index_label="pair_index"
        )
        meta = dict(
            self.metadata,
            start=self.timestamps[0].isoformat(),
            hours=len(self.timestamps),
            timezone=str(self.timestamps.tz),
        )
        (directory / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        return directory

    @classmethod
    def load(cls, directory: Path | str) -> "OdPanel":
        directory = Path(directory)
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        pairs = pd.read_csv(directory / "pairs.csv", dtype={"origin": str, "destination": str})
        start = pd.Timestamp(meta["start"]).tz_convert(meta.get("timezone", "Asia/Shanghai"))
        timestamps = pd.date_range(start, periods=int(meta["hours"]), freq="h")
        return cls(
            timestamps,
            list(pairs.origin),
            list(pairs.destination),
            np.load(directory / "flows.npy", mmap_mode="r"),
            meta,
        )


def build_od_panel(
    h5_path: Path | str,
    hdf_group: str,
    output_dir: Path | str,
    timezone_name: str = "Asia/Shanghai",
    chunk_hours: int = 168,
    source_sha256: Optional[str] = None,
) -> OdPanel:
    """Streams 15-minute pair columns ``origin|destination`` into an hourly float32 memmap under ``output_dir``."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with h5py.File(h5_path, "r") as handle:
        index = handle[f"{hdf_group}/axis1"][:]
        columns = [item.decode() for item in handle[f"{hdf_group}/axis0"][:]]
        data = handle[f"{hdf_group}/block0_values"]
        steps = np.diff(index)
        resolution = int(np.median(steps) // NS_PER_MINUTE)
        if 60 % resolution or not np.all(steps == resolution * NS_PER_MINUTE):
            raise ValueError(f"{h5_path}: timestamps are not a contiguous {resolution}-minute series")
        per_hour = 60 // resolution
        local = pd.DatetimeIndex(index).tz_localize(timezone_name)
        first = int(np.argmax(local.minute == 0))
        hours = (len(index) - first) // per_hour
        flows = np.lib.format.open_memmap(
            output_dir / "flows.npy", mode="w+", dtype=np.float32, shape=(hours, len(columns))
        )
        invalid_pair_hours = 0
        for h0 in range(0, hours, chunk_hours):
            h1 = min(hours, h0 + chunk_hours)
            raw = data[first + h0 * per_hour : first + h1 * per_hour].astype(np.float64)
            raw[~np.isfinite(raw) | (raw < 0)] = np.nan
            hourly = raw.reshape(h1 - h0, per_hour, len(columns)).sum(axis=1)
            invalid_pair_hours += int(np.isnan(hourly).sum())
            flows[h0:h1] = hourly
        flows.flush()
    origins, destinations = zip(*(column.split("|") for column in columns))
    metadata = {
        "source": Path(h5_path).name,
        "source_sha256": source_sha256,
        "source_resolution_minutes": resolution,
        "pairs": len(columns),
        "invalid_pair_hours": invalid_pair_hours,
        "coverage_note": OD_COVERAGE_NOTE,
        "built_at": datetime.now(timezone.utc).isoformat(),
        "data_use": "internal research use only; do not commit or redistribute",
    }
    return OdPanel(local[first::per_hour][:hours], list(origins), list(destinations), flows, metadata)
