"""Hourly gridded precipitation over Beijing from Open-Meteo's historical ECMWF IFS archive (~9 km, 0.1 deg lattice).

This is model data, not gauge data, and it smooths convective cores badly: on 2024-05-25 the Capital Airport
station logged 67 mm while every Open-Meteo product near the airport gave 13-15 mm (ECMWF IFS 15.0, ERA5 seamless
13.4; ``era5_land`` returns no precipitation at all). Use it for event screening, baseline rain-day exclusion and
as a coarse exposure covariate only; never present it as observed cell rainfall. Gauge or satellite rainfall
(Beijing Water Authority stations, GPM IMERG) should replace it for exposure analysis.

Stored at ``data/beijing_sources/gridded_hourly_precip.npz`` (public data, Open-Meteo CC BY 4.0) with ``times``
(local ISO strings), ``lon``/``lat`` (points), ``precip_mm`` (hours x points) and ``source``.
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Dict, Optional, Tuple
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths

DEFAULT_PATH = ProjectPaths.DATA_DIR / "beijing_sources" / "gridded_hourly_precip.npz"
MODEL = "ecmwf_ifs"
BEIJING_BOUNDS = (115.4, 39.4, 117.55, 41.1)  # lon_min, lat_min, lon_max, lat_max
STEP_DEG = 0.1
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"


def lattice_points(bounds: Tuple[float, float, float, float] = BEIJING_BOUNDS, step: float = STEP_DEG) -> pd.DataFrame:
    lon = np.round(np.arange(bounds[0], bounds[2] + 1e-9, step), 3)
    lat = np.round(np.arange(bounds[1], bounds[3] + 1e-9, step), 3)
    grid_lon, grid_lat = np.meshgrid(lon, lat)
    return pd.DataFrame({"lon": grid_lon.ravel(), "lat": grid_lat.ravel()})


def download_gridded_precip(
    start_date: str = "2023-08-25",
    end_date: str = "2024-07-11",
    path: Path | str = DEFAULT_PATH,
    batch: int = 40,
    pause_s: float = 2.0,
) -> Path:
    """Fetches hourly ECMWF IFS precipitation (Open-Meteo archive, ``MODEL``) for the lattice in batches and writes a
    compressed archive. Batch responses are cached for resumption; cache files and the archive are written atomically,
    so an interrupted run never leaves a truncated file that a later run would read."""
    from urban_resilience.fileio import atomic_path, write_text_atomic

    points = lattice_points()
    cache = ProjectPaths.DATA_DIR / "beijing_sources" / "raw" / f"{MODEL}_precip_batches"  # git-ignored resume cache
    cache.mkdir(parents=True, exist_ok=True)
    columns = []
    times = None
    for b0 in range(0, len(points), batch):
        chunk = points.iloc[b0:b0 + batch]
        cached = cache / f"{start_date}_{end_date}_{b0:04d}_{len(chunk)}.json"
        if cached.is_file():
            payload = json.loads(cached.read_text(encoding="utf-8"))
        else:
            query = urllib.parse.urlencode({
                "latitude": ",".join(f"{v:.3f}" for v in chunk.lat),
                "longitude": ",".join(f"{v:.3f}" for v in chunk.lon),
                "start_date": start_date,
                "end_date": end_date,
                "hourly": "precipitation",
                "models": MODEL,
                "timezone": "Asia/Shanghai",
            })
            request = urllib.request.Request(f"{ARCHIVE_URL}?{query}", headers={"User-Agent": "research-client"})
            for attempt in range(8):
                try:
                    with urllib.request.urlopen(request, timeout=300) as response:
                        payload = json.load(response)
                    break
                except OSError:
                    if attempt == 7:
                        raise
                    time.sleep(min(60, 5 * 2 ** attempt))
            write_text_atomic(cached, json.dumps(payload))
            time.sleep(pause_s)
        payload = payload if isinstance(payload, list) else [payload]
        for block in payload:
            if times is None:
                times = block["hourly"]["time"]
            elif block["hourly"]["time"] != times:
                raise ValueError("Inconsistent time axes across Open-Meteo responses")
            values = block["hourly"]["precipitation"]
            if all(v is None for v in values):
                raise ValueError(f"{MODEL} returned no precipitation for ({block['latitude']}, {block['longitude']})")
            columns.append(np.asarray([np.nan if v is None else v for v in values], dtype=float))
    precip = np.column_stack(columns).astype(np.float32)  # NaN where the archive has no value
    path = Path(path)
    with atomic_path(path) as tmp, tmp.open("wb") as stream:  # a file object keeps savez from renaming it
        np.savez_compressed(
            stream,
            times=np.asarray(times),
            lon=points.lon.to_numpy(),
            lat=points.lat.to_numpy(),
            precip_mm=precip,
            source=np.asarray(f"Open-Meteo archive, models={MODEL}, hourly precipitation, {start_date}..{end_date}"),
        )
    return path


class GriddedPrecip:
    """Loaded lattice with helpers for city series and per-location (nearest point) series."""

    def __init__(self, path: Path | str = DEFAULT_PATH):
        archive = np.load(path, allow_pickle=False)
        self.times = pd.DatetimeIndex(pd.to_datetime(archive["times"])).tz_localize("Asia/Shanghai")
        self.lon = archive["lon"]
        self.lat = archive["lat"]
        self.precip = archive["precip_mm"]
        self.source = str(archive["source"])

    def city_hourly(self, mask: Optional[np.ndarray] = None) -> pd.Series:
        values = self.precip if mask is None else self.precip[:, mask]
        return pd.Series(np.nanmean(values, axis=1), index=self.times, name="city_mean_mm")

    def city_daily(self) -> pd.DataFrame:
        hourly = pd.DataFrame(self.precip, index=self.times)
        daily = hourly.resample("D").sum(min_count=1)
        return pd.DataFrame({"city_mean_mm": daily.mean(axis=1), "max_point_mm": daily.max(axis=1)})

    def nearest_index(self, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
        """Nearest lattice point for each location (planar approximation is adequate at 0.1 degrees)."""
        dx = (np.asarray(lon)[:, None] - self.lon[None, :]) * np.cos(np.radians(40.0))
        dy = np.asarray(lat)[:, None] - self.lat[None, :]
        return np.argmin(dx * dx + dy * dy, axis=1)

    def at_locations(
        self, lon: np.ndarray, lat: np.ndarray, start=None, end=None
    ) -> Dict[str, np.ndarray]:
        """Hourly rain at the nearest lattice point of each WGS-84 location, for ``[start, end)`` when given."""
        idx = self.nearest_index(lon, lat)
        rows = np.ones(len(self.times), dtype=bool)
        if start is not None:
            rows &= self.times >= pd.Timestamp(start)
        if end is not None:
            rows &= self.times < pd.Timestamp(end)
        return {"point_index": idx, "precip_mm": self.precip[rows][:, idx], "times": self.times[rows]}
