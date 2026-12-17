"""Static built-environment features per 500 m cell (``b_`` prefix), aggregated to panel units.

Rasters are WGS-84 while Gaode cell centres are GCJ-02 (about 0.55 km apart in Beijing), so every pixel centre
is converted to GCJ-02 before it is assigned to the nearest cell centre within half a cell diagonal.

* ``b_pop_density``: WorldPop R2025A 100 m persons (2023 snapshot, modeled estimate) per km^2; unsettled
  (nodata) pixels count as zero and are flagged in ``b_pop_unsettled``;
* ``b_elevation_m``, ``b_slope_deg``, ``b_steep_share``: Copernicus DEM 30 m (a surface model), block-averaged
  to ~150 m before slope so buildings do not read as cliffs.

Static features are time-invariant snapshots; they carry no event information, so they are not cut-off bound.

Per-cell features (and their caches ``static_cells.csv``, ``osm_cells.csv``, ``euluc_cells.csv``) are computed on the
full 500 m lattice of the coordinate table (``lattice_cells``): a point goes to the nearest cell centre, so computing
them on a subset of cells would pull points of missing neighbours into edge cells. Panel units then average their
member cells.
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
from urban_resilience.data.static_features import (  # noqa: F401 - membership helpers re-exported for callers
    aggregate_to_units,
    block_membership,
    panel_static_features,
    read_cell_table,
    unit_membership,
)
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


def lattice_cells() -> pd.DataFrame:
    """Every 500 m cell of the registered coordinate table: the assignment lattice of all per-cell static features."""
    from urban_resilience.grid.build import load_registry, registry_path
    from urban_resilience.grid.cells import load_grid_cells

    registry = load_registry()
    return load_grid_cells(registry_path().parent / registry["files"]["coordinates"]["path"])


def _cell_table(path: Path, cells: pd.DataFrame, compute, lattice) -> pd.DataFrame:
    """A per-cell feature table from its cache (``data.static_features.read_cell_table``, coverage-checked), else
    computed on the full lattice and cached (atomically)."""
    from urban_resilience.fileio import atomic_path

    if path.is_file():
        return read_cell_table(path, cells)
    table = compute(lattice())
    table.index = table.index.astype(str)
    with atomic_path(path) as tmp:
        table.to_csv(tmp, index_label="cell_id")
    return table


def static_features_for_panels(
    cells: pd.DataFrame,
    panels: Dict[str, GridPanel],
    cache: Optional[Path] = None,
    lattice: Optional[pd.DataFrame] = None,
) -> Dict[str, pd.DataFrame]:
    """Builds any missing per-cell cache (on ``lattice``, default ``lattice_cells()``: the full coordinate table),
    then returns the static ``b_`` features of each named panel (``data.static_features.panel_static_features``).

    ``cells`` are the panels' 500 m member cells (block units average them). ``panels={}`` only builds the caches."""
    cache = Path(cache or ProjectPaths.OUTPUTS_DIR / "grid" / "features" / "static_cells.csv")
    cache.parent.mkdir(parents=True, exist_ok=True)
    full: Dict[str, pd.DataFrame] = {}

    def get_lattice() -> pd.DataFrame:
        if "cells" not in full:
            full["cells"] = lattice if lattice is not None else lattice_cells()
        return full["cells"]

    def osm(lat: pd.DataFrame) -> pd.DataFrame:
        from urban_resilience.grid.osm_features import cell_osm_features

        return cell_osm_features(lat)

    _cell_table(cache, cells, cell_static_features, get_lattice)
    _cell_table(cache.parent / "osm_cells.csv", cells, osm, get_lattice)
    from urban_resilience.grid.euluc_features import ARCHIVE, euluc_features

    euluc_cache = cache.parent / "euluc_cells.csv"
    if euluc_cache.is_file() or ARCHIVE.is_file():  # optional: EULUC is downloaded separately (data/beijing_requests)
        _cell_table(euluc_cache, cells, euluc_features, get_lattice)
    return panel_static_features(cells, panels, cache.parent)
