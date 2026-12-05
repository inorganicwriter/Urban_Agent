"""Explicit scenario profiles for supported hazard types."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from urban_resilience.data.terrain import flash_flood_exposure
from urban_resilience.types import HazardType, UrbanZone


HAZARD_DESCRIPTIONS: Dict[HazardType, str] = {
    HazardType.RAIN_STORM: "extreme rainfall and urban waterlogging",
    HazardType.URBAN_FLOOD: "pluvial flooding with drainage and low-elevation exposure",
    HazardType.TYPHOON: "typhoon wind, rain, and coastal surge",
    HazardType.EXTREME_HEAT: "sustained extreme heat and built-environment exposure",
    HazardType.TRANSIT_FAILURE: "transit service interruption and commuter exposure",
}

HAZARD_DYNAMIC_PARAMETERS: Dict[HazardType, Tuple[float, float]] = {
    HazardType.RAIN_STORM: (0.75, 1.00),
    HazardType.URBAN_FLOOD: (0.90, 0.75),
    HazardType.TYPHOON: (0.85, 0.85),
    HazardType.EXTREME_HEAT: (0.45, 0.55),
    HazardType.TRANSIT_FAILURE: (0.65, 1.20),
}


def build_hazard_forecast(
    hazard_type: HazardType,
    start_hour: int,
    duration_hours: int,
    peak_intensity: float,
    total_hours: int,
) -> np.ndarray:
    forecast = np.zeros(total_hours, dtype=float)
    hours = np.arange(total_hours)
    in_window = (hours >= start_hour) & (hours < start_hour + duration_hours)
    event_hours = hours[in_window]

    if hazard_type == HazardType.RAIN_STORM:
        center = start_hour + duration_hours / 2.0
        sigma = duration_hours / 3.0
        forecast[in_window] = peak_intensity * np.exp(-((event_hours - center) ** 2) / (2 * sigma**2))
        return forecast

    phase = (event_hours - start_hour + 0.5) / duration_hours
    if hazard_type == HazardType.URBAN_FLOOD:
        shape = np.maximum(0.05, np.sin(np.pi * phase) ** 0.7)
    elif hazard_type == HazardType.TYPHOON:
        shape = np.where(
            phase < 0.45,
            np.sin(phase / 0.45 * np.pi / 2.0),
            np.cos((phase - 0.45) / 0.55 * np.pi / 2.0),
        )
    elif hazard_type == HazardType.EXTREME_HEAT:
        shape = 0.70 + 0.30 * np.sin(np.pi * phase)
    else:
        shape = 1.0 - 0.35 * phase

    forecast[in_window] = peak_intensity * np.clip(shape, 0.05, 1.0)
    return forecast


def compute_zone_hazard_intensity(
    hazard_type: HazardType,
    zone: UrbanZone,
    peak_intensity: float,
    relative_low_terrain: Optional[float] = None,
) -> float:
    """Heuristic zone hazard intensity on [0, 1] for a scenario peak.

    ``relative_low_terrain`` is the zone's city-relative low-lying index from
    :func:`urban_resilience.data.terrain.relative_low_terrain_index`. Callers with a full city context should
    pass it; without it the legacy absolute-elevation proxy ``(50 - elevation_m) / 50`` is used, which is only
    meaningful for low-lying coastal cities. Rain and flood hazards take the larger of the low-lying and the
    mountain flash-flood exposure, so steep districts are no longer treated as the safest.
    Coefficients are scenario heuristics, not calibrated against observed impacts.
    """
    if zone.attribute_provenance.get("hazard_exposure") == "unavailable":
        return float(np.clip(peak_intensity * 0.5, 0.1, 1.0))

    if relative_low_terrain is not None:
        elevation = float(np.clip(relative_low_terrain, 0.0, 1.0))
    else:
        elevation = max(0.0, (50.0 - zone.elevation_m) / 50.0)
    flash = flash_flood_exposure(zone) or 0.0
    water_terrain = max(elevation, flash)
    coastal = zone.is_coastal is True and zone.elevation_m < 10.0
    drainage_relief = (
        float(np.clip((zone.drainage_capacity - 30.0) / 35.0, 0.0, 1.0))
        if zone.drainage_capacity is not None
        else None
    )
    density = float(np.clip(zone.population / max(zone.area_sqkm, 1e-9) / 50000.0, 0.0, 1.0))
    ecological = sum(zone.land_use_mix.get(k, 0.0) for k in ("ecological", "ecological_tourism", "nature_mountain"))
    built_exposure = float(np.clip(1.0 - ecological, 0.0, 1.0))
    transit_dependency = float(np.clip(zone.transit_stop_count / 50.0, 0.0, 1.0))
    office_share = zone.poi_counts.get("office", 0) / max(1, sum(zone.poi_counts.values()))
    road_bottleneck = float(np.clip((10.0 - zone.road_density_km_per_sqkm) / 10.0, 0.0, 1.0))
    drainage_gap = 0.0 if drainage_relief is None else 1.0 - drainage_relief

    if hazard_type == HazardType.RAIN_STORM:
        factor = 0.50 + 0.35 * water_terrain + (0.30 if coastal else 0.05)
    elif hazard_type == HazardType.URBAN_FLOOD:
        factor = 0.40 + 0.40 * water_terrain + 0.20 * drainage_gap + (0.15 if coastal else 0.0)
    elif hazard_type == HazardType.TYPHOON:
        factor = 0.60 + 0.10 * elevation + (0.30 if coastal else 0.05)
    elif hazard_type == HazardType.EXTREME_HEAT:
        factor = 0.40 + 0.30 * built_exposure + 0.20 * density + 0.10 * drainage_gap
    else:
        factor = 0.25 + 0.35 * transit_dependency + 0.25 * office_share + 0.15 * road_bottleneck

    return float(np.clip(peak_intensity * factor, 0.0, 1.0))
