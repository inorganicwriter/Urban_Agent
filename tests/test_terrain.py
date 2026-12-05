"""City-relative terrain exposure and terrain-driven follow-up rules."""

import numpy as np
import pandas as pd

from urban_resilience.agents.resilience_synthesis import terrain_follow_up_reason
from urban_resilience.data.beijing_context_builder import slope_degrees
from urban_resilience.data.hazard_profiles import compute_zone_hazard_intensity
from urban_resilience.data.terrain import flash_flood_exposure, relative_low_terrain_index
from urban_resilience.types import HazardType, UrbanZone


def _zone(zid, elevation, steep=None, provenance=None):
    return UrbanZone(
        zone_id=zid,
        name=zid,
        latitude=40.0,
        longitude=116.0,
        area_sqkm=100.0,
        population=1e5,
        gdp_per_capita=None,
        elevation_m=elevation,
        steep_terrain_ratio=steep,
        is_coastal=False,
        attribute_provenance=provenance or {"terrain_relief": "test"},
    )


def test_relative_low_terrain_is_city_relative_not_absolute():
    # Beijing-like elevations: every zone is far above the old 6 m cutoff.
    zones = {f"Z{i}": _zone(f"Z{i}", elev) for i, elev in enumerate([19, 30, 46, 87, 385, 733])}
    index = relative_low_terrain_index(zones)
    assert index["Z0"] == 1.0
    assert index["Z5"] == 0.0
    assert index["Z0"] > index["Z1"] > index["Z2"]
    assert index["Z3"] == index["Z4"] == 0.0  # upper half accrues no low-lying exposure


def test_relative_low_terrain_handles_ties_missing_and_single_zone():
    zones = {
        "A": _zone("A", 10.0),
        "B": _zone("B", 10.0),
        "C": _zone("C", 50.0),
        "D": _zone("D", 5.0, provenance={"elevation": "unavailable"}),
    }
    index = relative_low_terrain_index(zones)
    assert index["A"] == index["B"]
    assert index["D"] is None
    assert relative_low_terrain_index({"A": _zone("A", 10.0)}) == {"A": 0.0}


def test_flash_flood_exposure_saturates_and_respects_unavailable():
    assert flash_flood_exposure(_zone("M", 700, steep=0.61)) == 1.0
    assert np.isclose(flash_flood_exposure(_zone("P", 40, steep=0.1)), 0.2)
    assert flash_flood_exposure(_zone("U", 40, steep=None)) is None
    assert flash_flood_exposure(_zone("X", 40, steep=0.5, provenance={"terrain_relief": "unavailable"})) is None


def test_rainstorm_intensity_no_longer_treats_mountains_as_safest():
    plain = _zone("PLAIN_MID", 87.0, steep=0.0)
    mountain = _zone("MOUNTAIN", 733.0, steep=0.61)
    assert compute_zone_hazard_intensity(
        HazardType.RAIN_STORM, mountain, 0.85, relative_low_terrain=0.0
    ) > compute_zone_hazard_intensity(HazardType.RAIN_STORM, plain, 0.85, relative_low_terrain=0.0)
    # Heat is unaffected by flood terrain terms.
    assert compute_zone_hazard_intensity(
        HazardType.EXTREME_HEAT, mountain, 0.85, relative_low_terrain=0.0
    ) == compute_zone_hazard_intensity(
        HazardType.EXTREME_HEAT, _zone("M2", 733.0, steep=0.0), 0.85, relative_low_terrain=0.0
    )


def test_terrain_follow_up_reason_rules():
    base = {"hazard_intensity": 0.7, "water_hazard": True}
    flash = pd.Series({**base, "flash_flood_exposure": 0.9, "relative_low_terrain": 0.0})
    low = pd.Series({**base, "flash_flood_exposure": 0.0, "relative_low_terrain": 0.9})
    neither = pd.Series({**base, "flash_flood_exposure": 0.1, "relative_low_terrain": 0.1})
    heat = pd.Series({**base, "water_hazard": False, "flash_flood_exposure": 0.9, "relative_low_terrain": 0.9})
    weak = pd.Series({**base, "hazard_intensity": 0.5, "flash_flood_exposure": 0.9, "relative_low_terrain": 0.9})
    missing = pd.Series({**base, "flash_flood_exposure": np.nan, "relative_low_terrain": np.nan})
    assert "flash-flood" in terrain_follow_up_reason(flash)
    assert "waterlogging" in terrain_follow_up_reason(low)
    for row in (neither, heat, weak, missing):
        assert terrain_follow_up_reason(row) is None


def test_slope_degrees_matches_known_gradient():
    # 1 arc-second pixels near 40N; a 10 m rise per pixel row is about a 17.9 degree slope (dy ~ 30.7 m).
    pixel = 1.0 / 3600.0
    elevation = np.tile(np.arange(5, dtype=float)[:, None] * 10.0, (1, 5))
    latitudes = 40.0 - (np.arange(5) + 0.5) * pixel
    slope = slope_degrees(elevation, pixel, -pixel, latitudes)
    expected = np.degrees(np.arctan(10.0 / (pixel * 110_574.0)))
    assert np.allclose(slope, expected, atol=1e-6)
    assert np.allclose(slope_degrees(np.ones((4, 4)), pixel, -pixel, latitudes[:4]), 0.0)


def test_spatial_follow_up_recomputes_redundancy_from_impaired_neighbours():
    from urban_resilience.agents.follow_up_refinement import STATUS_NO_EFFECT, STATUS_REFINED, refine_spatial
    from urban_resilience.types import UrbanContext

    zones = {zid: _zone(zid, 50.0) for zid in ("A", "B", "C", "D")}
    adjacency = {"A": ["B", "C", "D"], "B": ["A"], "C": ["A"], "D": ["A"]}
    ctx = UrbanContext(city_name="Test", zones=zones, road_adjacency=adjacency)

    calm = refine_spatial("A", 0.8, ctx, {"A": 0.9, "B": 0.2, "C": 0.2, "D": 0.2})
    assert calm.status == STATUS_NO_EFFECT and not calm.refined_metrics

    hit = refine_spatial("A", 0.8, ctx, {"A": 0.9, "B": 0.9, "C": 0.9, "D": 0.2})
    assert hit.status == STATUS_REFINED
    assert hit.diagnostics["impaired_neighbours"] == ["B", "C"]
    assert 0.0 < hit.refined_metrics["spatial_redundancy_score"] < 0.8

    worse = refine_spatial("A", 0.8, ctx, {"A": 0.9, "B": 0.9, "C": 0.9, "D": 0.9})
    assert worse.refined_metrics["spatial_redundancy_score"] < hit.refined_metrics["spatial_redundancy_score"]
