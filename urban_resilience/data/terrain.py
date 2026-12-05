"""City-relative terrain exposure indices.

Absolute elevation cutoffs (e.g. "below 6 m") only make sense for one city: they were tuned for coastal
Shenzhen and never trigger in Beijing, where district means range from about 19 m to 734 m. These helpers
express terrain exposure relative to the city being analysed, and separate two flood mechanisms:

* low-lying waterlogging: zones that sit low *within this city* collect runoff (pluvial ponding);
* mountain flash flooding: steep terrain concentrates runoff into valleys (e.g. Beijing "23.7", 2023,
  which hit Mentougou and Fangshan hardest despite their high mean elevation).

Both indices are heuristic exposure proxies on [0, 1], not calibrated hazard probabilities.
"""

from __future__ import annotations

from typing import Dict, Mapping, Optional

import numpy as np

from urban_resilience.types import UrbanZone

# Only the lower half of the city's elevation ranking accrues low-lying exposure; index >= 0.5 is the
# lowest quartile of zones.
LOW_LYING_THRESHOLD = 0.5
# Steep-terrain share at which flash-flood exposure saturates at 1.0 (half of the zone steeper than 15 deg).
STEEP_SATURATION_RATIO = 0.5
# Exposure >= 0.4 means at least 20% steep terrain (Beijing plains districts are below 2%).
FLASH_FLOOD_THRESHOLD = 0.4


def _elevation_available(zone: UrbanZone) -> bool:
    return zone.attribute_provenance.get("elevation") != "unavailable" and np.isfinite(zone.elevation_m)


def relative_low_terrain_index(zones: Mapping[str, UrbanZone]) -> Dict[str, Optional[float]]:
    """Rank-based low-lying index: 1.0 for the city's lowest zone, falling to 0.0 at the median and above.

    Ties share their average rank. Zones without elevation data map to None; a city with a single usable
    zone gets 0.0 because "low within the city" is undefined there.
    """
    usable = {zid: float(zone.elevation_m) for zid, zone in zones.items() if _elevation_available(zone)}
    result: Dict[str, Optional[float]] = {zid: None for zid in zones}
    if not usable:
        return result
    if len(usable) == 1:
        result.update({zid: 0.0 for zid in usable})
        return result
    ids = list(usable)
    values = np.array([usable[zid] for zid in ids])
    # Average rank for ties, 0 = lowest elevation.
    order = values.argsort(kind="mergesort")
    ranks = np.empty(len(values))
    ranks[order] = np.arange(len(values), dtype=float)
    for value in np.unique(values):
        tied = values == value
        ranks[tied] = ranks[tied].mean()
    scale = len(values) - 1
    for zid, rank in zip(ids, ranks):
        result[zid] = float(max(0.0, 1.0 - 2.0 * rank / scale))
    return result


def flash_flood_exposure(zone: UrbanZone) -> Optional[float]:
    """Steep-terrain share (slope >= 15 deg) scaled to saturate at STEEP_SATURATION_RATIO; None if unknown."""
    if zone.attribute_provenance.get("terrain_relief") == "unavailable" or zone.steep_terrain_ratio is None:
        return None
    return float(np.clip(zone.steep_terrain_ratio / STEEP_SATURATION_RATIO, 0.0, 1.0))
