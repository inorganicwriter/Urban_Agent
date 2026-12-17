"""GCJ-02 <-> WGS-84 conversion; moved to :mod:`urban_resilience.core.crs` (re-exported here)."""

from urban_resilience.core.crs import gcj02_to_wgs84, wgs84_to_gcj02

__all__ = ["gcj02_to_wgs84", "wgs84_to_gcj02"]
