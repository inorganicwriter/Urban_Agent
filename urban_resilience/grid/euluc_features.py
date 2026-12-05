"""EULUC-China 2.0 land-use features per 500 m cell (``b_euluc_`` prefix).

Source: EULUC China 2.0, Essential Urban Land Use Categories Map across China for 2022, Zenodo record 16794007
(DOI 10.5281/zenodo.16794007), ``EULUC_China_20_GDB.zip`` (MD5 fa8235fe2a8a7aeda807fe75436271a4), CC BY 4.0.
Parcels are WGS-84; the dataset is split into two layers (``EULUC_China_20_1``/``_2``) that are read together.
Roads (class 401) carry no class value in the product, so road land is not represented here.

Parcels are rasterised on a ~50 m WGS-84 grid, each pixel is assigned to the nearest Gaode cell centre after
GCJ-02 conversion, and per-cell shares are pixel counts over all pixels of the cell.

* ``b_euluc_urban_share``: share of the cell covered by any mapped urban parcel;
* ``b_euluc_<group>_share``: residential, commercial (office + commercial service), industrial, transport
  (stations + airport), public (administrative, education, medical, sport/culture), green (park/greenspace);
* ``b_euluc_mix_entropy``: Shannon entropy of the 11 classes within the mapped part, normalised to [0, 1].
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths
from urban_resilience.grid.static_features import CellAssigner

ARCHIVE = ProjectPaths.DATA_DIR / "beijing_sources" / "raw" / "euluc" / "EULUC_China_20_GDB.zip"
LAYERS = ("EULUC_China_20_1", "EULUC_China_20_2")
CLASS_NAMES = {
    0: "residential",
    1: "business_office",
    2: "commercial_service",
    3: "industrial",
    4: "transport_station",
    5: "airport",
    6: "administrative",
    7: "educational",
    8: "medical",
    9: "sport_cultural",
    10: "park_green",
}
GROUPS = {
    "residential": (0,),
    "commercial": (1, 2),
    "industrial": (3,),
    "transport": (4, 5),
    "public": (6, 7, 8, 9),
    "green": (10,),
}


def _gdb_path(archive: Path) -> str:
    return f"/vsizip/{archive.as_posix()}/EULUC_China_20_GDB/EULUC_China_20.gdb"


def read_parcels(bounds: tuple, archive: Optional[Path] = None):
    """Parcels intersecting ``bounds`` (WGS-84) from both layers, with an integer ``cls`` column."""
    import warnings

    import geopandas as gpd
    import pyogrio

    path = _gdb_path(Path(archive or ARCHIVE))
    frames = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # spatial index depth warning from the FileGDB driver
        for layer in LAYERS:
            frames.append(pyogrio.read_dataframe(path, layer=layer, bbox=bounds, columns=["Class"]))
    parcels = gpd.GeoDataFrame(pd.concat(frames, ignore_index=True), crs=frames[0].crs)
    parcels = parcels[parcels["Class"].notna()].copy()
    parcels["cls"] = parcels["Class"].astype(int)
    return parcels[parcels["cls"].isin(CLASS_NAMES)]


def class_shares_by_cell(cells: pd.DataFrame, parcels, resolution_deg: float = 0.0005) -> pd.DataFrame:
    """Per-cell share of pixels in each EULUC class (columns are class codes) plus the unmapped remainder."""
    from rasterio import features as rio_features
    from rasterio.transform import from_origin

    assigner = CellAssigner(cells)
    west, south, east, north = assigner.wgs_bounds()
    width = int(np.ceil((east - west) / resolution_deg))
    height = int(np.ceil((north - south) / resolution_deg))
    transform = from_origin(west, north, resolution_deg, resolution_deg)
    # one pass: pixel value = class code + 1, 0 = no mapped parcel
    raster = rio_features.rasterize(
        ((geom, int(cls) + 1) for geom, cls in zip(parcels.geometry, parcels["cls"])),
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype="uint8",
    ).ravel()
    lon = west + (np.arange(width) + 0.5) * resolution_deg
    lat = north - (np.arange(height) + 0.5) * resolution_deg
    grid_lon, grid_lat = np.meshgrid(lon, lat)
    cell_of_pixel = assigner.assign(grid_lon.ravel(), grid_lat.ravel())
    inside = cell_of_pixel >= 0
    total = np.bincount(cell_of_pixel[inside], minlength=len(cells)).astype(float)
    shares = {}
    for code in CLASS_NAMES:
        hits = np.bincount(cell_of_pixel[inside], weights=(raster[inside] == code + 1), minlength=len(cells))
        with np.errstate(all="ignore"):
            shares[code] = np.where(total > 0, hits / total, np.nan)
    return pd.DataFrame(shares, index=cells.index)


def euluc_features(cells: pd.DataFrame, archive: Optional[Path] = None) -> pd.DataFrame:
    parcels = read_parcels(CellAssigner(cells).wgs_bounds(), archive)
    shares = class_shares_by_cell(cells, parcels)
    out = pd.DataFrame(index=cells.index)
    mapped = shares.sum(axis=1)
    out["b_euluc_urban_share"] = mapped
    for group, codes in GROUPS.items():
        out[f"b_euluc_{group}_share"] = shares[list(codes)].sum(axis=1)
    within = shares.div(mapped.where(mapped > 0), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -(within * np.log(within.where(within > 0, 1))).sum(axis=1) / np.log(len(CLASS_NAMES))
    out["b_euluc_mix_entropy"] = entropy.where(mapped > 0, 0.0)
    out.attrs["parcels"] = len(parcels)
    return out
