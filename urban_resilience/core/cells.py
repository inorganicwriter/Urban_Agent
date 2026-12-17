"""Grid cell geometry: lattice indices, projected coordinates, district membership and neighbours.

Beijing 500 m grid ids look like ``210360_110855`` (x-code, y-code). Codes advance by 5 per cell but restart at
integer degrees (117 E, 41 N), where one narrower column/row appears. Lattice indices are therefore the rank of
each code among the observed codes, which keeps adjacency and multi-scale blocking regular; physical distances
use the cell-centre coordinates.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

KM_PER_DEG_LAT = 110.574


def load_grid_cells(
    coordinates_path: Path | str,
    district_weights_path: Optional[Path | str] = None,
    cell_ids: Optional[Iterable[str]] = None,
) -> pd.DataFrame:
    """Returns one row per cell indexed by ``geoid`` with lattice indices, km coordinates and district.

    Lattice indices (``col``, ``row``) are computed over the full coordinate table so they stay stable when
    ``cell_ids`` selects a subset.
    """
    coords = pd.read_csv(coordinates_path, sep="\t", dtype={"geoid_500": str}).rename(columns={"geoid_500": "geoid"})
    codes = coords["geoid"].str.split("_", expand=True).astype(int)
    coords["x_code"], coords["y_code"] = codes[0], codes[1]
    coords["col"] = coords["x_code"].rank(method="dense").astype(int) - 1
    coords["row"] = coords["y_code"].rank(method="dense").astype(int) - 1
    lat0 = coords["latitude"].mean()
    coords["x_km"] = (coords["longitude"] - coords["longitude"].min()) * 111.320 * np.cos(np.radians(lat0))
    coords["y_km"] = (coords["latitude"] - coords["latitude"].min()) * KM_PER_DEG_LAT
    coords = coords.set_index("geoid")
    if district_weights_path is not None and Path(district_weights_path).is_file():
        weights = pd.read_csv(district_weights_path, dtype={"source_zone_id": str})
        top = weights.sort_values("weight", ascending=False).drop_duplicates("source_zone_id")
        coords["district"] = top.set_index("source_zone_id")["model_zone_id"].reindex(coords.index)
        coords["district_weight"] = top.set_index("source_zone_id")["weight"].reindex(coords.index)
    if cell_ids is not None:
        ids = list(cell_ids)
        missing = sorted(set(ids) - set(coords.index))
        if missing:
            raise ValueError(f"{len(missing)} cells lack coordinates, e.g. {missing[:3]}")
        coords = coords.loc[ids]
    return coords


def block_ids(cells: pd.DataFrame, factor: int, prefix: Optional[str] = None) -> pd.Series:
    """Maps each cell to a ``factor x factor`` lattice block id (e.g. factor 2 -> 1 km blocks)."""
    if factor < 1:
        raise ValueError("factor must be >= 1")
    label = prefix or f"{500 * factor}m"
    return (label + "_" + (cells["col"] // factor).astype(str) + "_" + (cells["row"] // factor).astype(str)).rename(
        "block_id"
    )


def lattice_neighbours(cells: pd.DataFrame, queen: bool = True) -> Dict[str, List[str]]:
    """Rook (4) or queen (8) lattice neighbours among the given cells."""
    position = {(int(c), int(r)): geoid for geoid, c, r in zip(cells.index, cells["col"], cells["row"])}
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if queen:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    return {
        geoid: [position[(c + dc, r + dr)] for dc, dr in offsets if (c + dc, r + dr) in position]
        for (c, r), geoid in position.items()
    }
