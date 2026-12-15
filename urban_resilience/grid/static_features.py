"""Static built-environment features per 500 m cell (``b_`` prefix), aggregated to panel units.

Rasters are WGS-84 while Gaode cell centres are GCJ-02 (about 0.55 km apart in Beijing), so every pixel centre
is converted to GCJ-02 before it is assigned to the nearest cell centre within half a cell diagonal.

* ``b_pop_density``: WorldPop R2025A 100 m persons (2023 snapshot, modeled estimate) per km^2; unsettled
  (nodata) pixels count as zero and are flagged in ``b_pop_unsettled``;
* ``b_elevation_m``, ``b_slope_deg``, ``b_steep_share``: Copernicus DEM 30 m (a surface model), block-averaged
  to ~150 m before slope so buildings do not read as cliffs.

Static features are time-invariant snapshots; they carry no event information, so they are not cut-off bound.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, Optional

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import from_bounds
from scipy.spatial import cKDTree

from urban_resilience.config import ProjectPaths
from urban_resilience.grid.cells import block_ids
from urban_resilience.grid.crs import gcj02_to_wgs84, wgs84_to_gcj02
from urban_resilience.grid.panel import GridPanel

RAW = ProjectPaths.DATA_DIR / "beijing_sources" / "raw"
KM_LON = 111.320 * np.cos(np.radians(40.0))
KM_LAT = 110.574
MAX_ASSIGN_KM = 0.36  # half the diagonal of a 500 m cell
STEEP_DEG = 15.0


class CellAssigner:
    """Assigns WGS-84 points to the nearest GCJ-02 cell centre within ``MAX_ASSIGN_KM``."""

    def __init__(self, cells: pd.DataFrame):
        self.cells = cells
        self.tree = cKDTree(np.c_[cells["longitude"].to_numpy() * KM_LON, cells["latitude"].to_numpy() * KM_LAT])

    def assign(self, lon_wgs: np.ndarray, lat_wgs: np.ndarray) -> np.ndarray:
        lon, lat = wgs84_to_gcj02(lon_wgs, lat_wgs)
        dist, idx = self.tree.query(np.c_[lon * KM_LON, lat * KM_LAT], distance_upper_bound=MAX_ASSIGN_KM)
        idx[~np.isfinite(dist)] = -1
        return idx

    def wgs_bounds(self, pad_deg: float = 0.02) -> tuple:
        lon, lat = gcj02_to_wgs84(self.cells["longitude"].to_numpy(), self.cells["latitude"].to_numpy())
        return lon.min() - pad_deg, lat.min() - pad_deg, lon.max() + pad_deg, lat.max() + pad_deg


def _pixel_centres(transform, shape, row_off=0, col_off=0):
    rows = np.arange(shape[0]) + row_off + 0.5
    cols = np.arange(shape[1]) + col_off + 0.5
    lon = transform.c + cols * transform.a
    lat = transform.f + rows * transform.e
    return np.meshgrid(lon, lat)


def _accumulate(assigner: CellAssigner, lon, lat, values, n_cells, sums, counts) -> None:
    ok = np.isfinite(values)
    idx = assigner.assign(lon[ok], lat[ok])
    keep = idx >= 0
    sums += np.bincount(idx[keep], weights=values[ok][keep], minlength=n_cells)
    counts += np.bincount(idx[keep], minlength=n_cells)


def population_by_cell(cells: pd.DataFrame, path: Optional[Path] = None) -> pd.DataFrame:
    path = Path(path or RAW / "worldpop_chn_2023_100m.tif")
    assigner = CellAssigner(cells)
    sums, counts = np.zeros(len(cells)), np.zeros(len(cells))
    with rasterio.open(path) as src:
        window = from_bounds(*assigner.wgs_bounds(), transform=src.transform).round_offsets().round_lengths()
        data = src.read(1, window=window, masked=True).astype(float).filled(np.nan)
        lon, lat = _pixel_centres(src.transform, data.shape, window.row_off, window.col_off)
    _accumulate(assigner, lon.ravel(), lat.ravel(), data.ravel(), len(cells), sums, counts)
    # R2025A is settlement-constrained: unsettled pixels are nodata, i.e. zero modeled population. Cells whose
    # pixels are all nodata (but inside the raster) are therefore 0, flagged in b_pop_unsettled.
    covered_s, covered_c = np.zeros(len(cells)), np.zeros(len(cells))
    _accumulate(assigner, lon.ravel(), lat.ravel(), np.ones(data.size), len(cells), covered_s, covered_c)
    persons = np.where(counts > 0, sums, np.where(covered_c > 0, 0.0, np.nan))
    return pd.DataFrame(
        {
            "b_pop_density": persons / 0.25,  # 0.25 km^2 per cell
            "b_pop_unsettled": ((counts == 0) & (covered_c > 0)).astype(float),
        },
        index=cells.index,
    )


def _block_mean(array: np.ndarray, block: int) -> np.ndarray:
    """Mean over non-overlapping ``block x block`` pixel blocks (edges that do not fill a block are dropped)."""
    rows, cols = (array.shape[0] // block) * block, (array.shape[1] // block) * block
    trimmed = array[:rows, :cols]
    return trimmed.reshape(rows // block, block, cols // block, block).mean(axis=(1, 3))


def slope_degrees(
    elevation: np.ndarray, pixel_deg_x: float, pixel_deg_y: float, row_latitudes: np.ndarray
) -> np.ndarray:
    """Slope in degrees for a geographic (EPSG:4326) elevation grid, with latitude-aware pixel spacing."""
    dy_m = abs(pixel_deg_y) * 110_574.0
    dx_m = abs(pixel_deg_x) * 111_320.0 * np.cos(np.radians(row_latitudes))[:, None]
    dz_dy, dz_dx = np.gradient(elevation)
    return np.degrees(np.arctan(np.hypot(dz_dx / dx_m, dz_dy / dy_m)))


def terrain_by_cell(cells: pd.DataFrame, tiles: Optional[Iterable[Path]] = None, block: int = 5) -> pd.DataFrame:
    assigner = CellAssigner(cells)
    n = len(cells)
    elev_s, elev_c = np.zeros(n), np.zeros(n)
    slope_s, slope_c = np.zeros(n), np.zeros(n)
    steep_s = np.zeros(n)
    for path in sorted(tiles or (RAW / "dem").glob("*.tif")):
        with rasterio.open(path) as src:
            tile = src.read(1, masked=True).astype(float).filled(np.nan)
            coarse = _block_mean(tile, block)
            t = src.transform * rasterio.Affine.scale(block, block)
        lon, lat = _pixel_centres(t, coarse.shape)
        slope = slope_degrees(coarse, t.a, t.e, lat[:, 0])
        flat_lon, flat_lat = lon.ravel(), lat.ravel()
        _accumulate(assigner, flat_lon, flat_lat, coarse.ravel(), n, elev_s, elev_c)
        _accumulate(assigner, flat_lon, flat_lat, slope.ravel(), n, slope_s, slope_c)
        steep_c = np.zeros(n)
        _accumulate(assigner, flat_lon, flat_lat, (slope.ravel() >= STEEP_DEG).astype(float), n, steep_s, steep_c)
    with np.errstate(all="ignore"):
        return pd.DataFrame(
            {
                "b_elevation_m": np.where(elev_c > 0, elev_s / elev_c, np.nan),
                "b_slope_deg": np.where(slope_c > 0, slope_s / slope_c, np.nan),
                "b_steep_share": np.where(slope_c > 0, steep_s / slope_c, np.nan),
            },
            index=cells.index,
        )


def cell_static_features(cells: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([population_by_cell(cells), terrain_by_cell(cells)], axis=1)


def unit_membership(panel: GridPanel, expanded_dir: Optional[Path] = None) -> pd.DataFrame:
    """``cell_id -> unit_id`` for any panel: identity, k x k blocks, or the expanded panel's adaptive units."""
    meta = panel.metadata
    if str(meta.get("coverage", "")).startswith("expanded"):
        directory = Path(expanded_dir or ProjectPaths.OUTPUTS_DIR / "grid" / "expanded_500m")
        return pd.read_csv(directory / "membership.csv", dtype={"cell_id": str, "unit_id": str})[["cell_id", "unit_id"]]
    if meta.get("block_factor"):
        raise ValueError("Block panels need their 500 m cell table; use block_membership(cells, factor)")
    return pd.DataFrame({"cell_id": panel.unit_ids, "unit_id": panel.unit_ids})


def block_membership(cells: pd.DataFrame, factor: int) -> pd.DataFrame:
    return pd.DataFrame({"cell_id": cells.index, "unit_id": block_ids(cells, factor).to_numpy()})


def aggregate_to_units(cell_features: pd.DataFrame, membership: pd.DataFrame) -> pd.DataFrame:
    """Densities and terrain means are averaged over member cells (equal-area 500 m cells)."""
    joined = membership.join(cell_features, on="cell_id")
    return joined.drop(columns="cell_id").groupby("unit_id").mean()


def static_features_for_panels(
    cells: pd.DataFrame, panels: Dict[str, GridPanel], cache: Optional[Path] = None
) -> Dict[str, pd.DataFrame]:
    """Static ``b_`` features for each named panel (``"500m"``, ``"1000m"``, ``"2000m"``, ``"expanded"``)."""
    cache = Path(cache or ProjectPaths.OUTPUTS_DIR / "grid" / "features" / "static_cells.csv")
    if cache.is_file():
        per_cell = pd.read_csv(cache, index_col=0, dtype={0: str})
        per_cell.index = per_cell.index.astype(str)
    else:
        per_cell = cell_static_features(cells)
        cache.parent.mkdir(parents=True, exist_ok=True)
        per_cell.to_csv(cache, index_label="cell_id")
    osm_cache = cache.parent / "osm_cells.csv"
    if osm_cache.is_file():
        osm = pd.read_csv(osm_cache, index_col=0, dtype={0: str})
        osm.index = osm.index.astype(str)
    else:
        from urban_resilience.grid.osm_features import cell_osm_features

        osm = cell_osm_features(cells)
        osm.to_csv(osm_cache, index_label="cell_id")
    per_cell = per_cell.join(osm, how="left")
    euluc_cache = cache.parent / "euluc_cells.csv"
    if euluc_cache.is_file():
        euluc = pd.read_csv(euluc_cache, index_col=0, dtype={0: str})
        euluc.index = euluc.index.astype(str)
        per_cell = per_cell.join(euluc, how="left")
    else:
        from urban_resilience.grid.euluc_features import ARCHIVE, euluc_features

        if ARCHIVE.is_file():  # optional: EULUC must be downloaded separately (see data/beijing_requests)
            euluc = euluc_features(cells)
            euluc.to_csv(euluc_cache, index_label="cell_id")
            per_cell = per_cell.join(euluc, how="left")
    out = {}
    for name, panel in panels.items():
        if name in ("1000m", "2000m"):
            membership = block_membership(cells, int(name[:-1]) // 500)
        else:
            membership = unit_membership(panel)
        out[name] = aggregate_to_units(per_cell, membership).reindex(panel.unit_ids)
    return out
