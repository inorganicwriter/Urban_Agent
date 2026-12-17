"""Reading static ``b_`` features: the per-cell caches and their aggregation to panel units.

The caches (``static_cells.csv``, ``osm_cells.csv``, optional ``euluc_cells.csv``) are built on the full 500 m lattice
by :mod:`urban_resilience.grid.static_features` (``build-grid-features``). This module only reads them, checks that they
cover the panel's cells, and averages member cells per unit, so the data layer needs no science code.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import pandas as pd

from urban_resilience.config import ProjectPaths
from urban_resilience.core.cells import block_ids
from urban_resilience.core.panel import GridPanel

STATIC_DIR = ProjectPaths.OUTPUTS_DIR / "grid" / "features"
EXPANDED_DIR = ProjectPaths.OUTPUTS_DIR / "grid" / "expanded_500m"
REQUIRED_TABLES = ("static_cells.csv", "osm_cells.csv")
OPTIONAL_TABLES = ("euluc_cells.csv",)


def read_cell_table(path: Path, cells: pd.DataFrame) -> pd.DataFrame:
    """One per-cell cache. A cache that lacks some of ``cells`` was built on another cell table and is refused, not
    silently joined as NaN."""
    table = pd.read_csv(path, index_col=0, dtype={0: str})
    table.index = table.index.astype(str)
    missing = pd.Index(cells.index.astype(str)).difference(table.index)
    if len(missing):
        raise ValueError(
            f"{path} lacks {len(missing)} of the panel's cells (e.g. {list(missing[:3])}); it was not built on the "
            "full 500 m lattice: delete it to rebuild"
        )
    return table


def cell_features(cells: pd.DataFrame, cache_dir: Path | str = STATIC_DIR) -> pd.DataFrame:
    """Every per-cell static feature (population and terrain, OSM, and EULUC when present) for the 500 m cells."""
    cache_dir = Path(cache_dir)
    missing = [name for name in REQUIRED_TABLES if not (cache_dir / name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"Static feature caches {missing} are missing in {cache_dir}: run `prepare_beijing_data.py "
            "build-grid-features` to build them"
        )
    per_cell = read_cell_table(cache_dir / REQUIRED_TABLES[0], cells)
    for name in (*REQUIRED_TABLES[1:], *OPTIONAL_TABLES):
        if (cache_dir / name).is_file():
            per_cell = per_cell.join(read_cell_table(cache_dir / name, cells), how="left")
    return per_cell


def unit_membership(panel: GridPanel, expanded_dir: Optional[Path] = None) -> pd.DataFrame:
    """``cell_id -> unit_id`` for any panel: identity, k x k blocks, or the expanded panel's adaptive units."""
    meta = panel.metadata
    if str(meta.get("coverage", "")).startswith("expanded"):
        directory = Path(expanded_dir or EXPANDED_DIR)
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


def panel_static_features(
    cells: pd.DataFrame,
    panels: Dict[str, GridPanel],
    cache_dir: Path | str = STATIC_DIR,
    expanded_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    """Static ``b_`` features per named panel (``"500m"``, ``"1000m"``, ``"2000m"``, ``"expanded"``), from the caches;
    ``cells`` are the panels' 500 m member cells."""
    per_cell = cell_features(cells, cache_dir)
    out = {}
    for name, panel in panels.items():
        if name in ("1000m", "2000m"):
            membership = block_membership(cells, int(name[:-1]) // 500)
        else:
            membership = unit_membership(panel, expanded_dir)
        out[name] = aggregate_to_units(per_cell, membership).reindex(panel.unit_ids)
    return out
