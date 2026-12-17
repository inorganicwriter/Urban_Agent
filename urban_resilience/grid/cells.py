"""Grid cell geometry; moved to :mod:`urban_resilience.core.cells` (re-exported here)."""

from urban_resilience.core.cells import KM_PER_DEG_LAT, block_ids, lattice_neighbours, load_grid_cells

__all__ = ["KM_PER_DEG_LAT", "block_ids", "lattice_neighbours", "load_grid_cells"]
