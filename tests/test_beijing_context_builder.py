"""Offline tests for Beijing public-data context construction."""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin
from shapely.geometry import box

import urban_resilience.data.beijing_context_builder as context_builder
from urban_resilience.data.beijing_context_builder import ADC_TO_ZONE, poi_category, raster_zone_stats
from urban_resilience.data.beijing_loader import DISTRICTS
from urban_resilience.data.beijing_registered_context import load_registered_context
from urban_resilience.data.hazard_profiles import compute_zone_hazard_intensity
from urban_resilience.types import HazardType, UrbanZone


def test_registered_context_uses_public_attributes(tmp_path: Path):
    boundaries = []
    attributes = {}
    for index, (zone_id, _, longitude, latitude) in enumerate(DISTRICTS):
        boundaries.append(
            {
                "zone_id": zone_id,
                "name_en": zone_id,
                "adcode": 110000 + index,
                "geometry": box(longitude - 0.01, latitude - 0.01, longitude + 0.01, latitude + 0.01),
            }
        )
        attributes[zone_id] = {
            "area_sqkm": 100.0,
            "population": 100000.0 + index,
            "elevation_m": 40.0 + index,
            "road_density_km_per_sqkm": 5.0,
            "transit_stop_count": 10,
            "poi_counts": {"office": 10, "commercial": 5, "transit": 2},
            "land_use_mix": {"office": 0.5, "commercial": 0.3, "transit": 0.2},
            "transit_lines": ["Line Test"],
            "drainage_capacity": None,
            "provenance": {
                "population": "worldpop_modeled_estimate_r2025a",
                "functional": "osm_poi_composition_proxy_coverage_limited",
            },
        }
    attributes["BJ_DONGCHENG"]["gdp_per_capita"] = 508000.0
    attributes["BJ_DONGCHENG"]["provenance"]["gdp"] = "official_document_reported_official"
    gpd.GeoDataFrame(boundaries, crs="EPSG:4326").to_file(tmp_path / "districts.geojson", driver="GeoJSON")
    (tmp_path / "district_attributes.json").write_text(json.dumps(attributes), encoding="utf-8")

    context = load_registered_context(tmp_path)
    assert len(context.zones) == 16
    assert context.zones["BJ_DONGCHENG"].population == 100000.0
    assert context.zones["BJ_DONGCHENG"].gdp_per_capita == 508000.0
    assert context.zones["BJ_XICHENG"].gdp_per_capita is None
    assert context.zones["BJ_DONGCHENG"].attribute_provenance["gdp"] == "official_document_reported_official"
    assert context.zones["BJ_DONGCHENG"].attribute_provenance["population"].startswith("worldpop")
    assert context.transit_lines[0]["line_name"] == "Line Test"
    assert context.provenance["spatial_mapping"].startswith("district_boundary")


def test_raster_zone_stats(tmp_path: Path):
    path = tmp_path / "population.tif"
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        width=10,
        height=10,
        count=1,
        dtype="float64",
        crs="EPSG:4326",
        transform=from_origin(116.0, 40.0, 0.1, 0.1),
    ) as target:
        target.write(np.ones((10, 10)), 1)
    districts = gpd.GeoDataFrame(
        [{"zone_id": "BJ_DONGCHENG", "geometry": box(116.0, 39.0, 116.5, 39.5)}],
        crs="EPSG:4326",
    )
    stats = raster_zone_stats(path, districts, "population")
    assert stats["BJ_DONGCHENG"]["sum"] == 25.0


def test_poi_category_mapping():
    assert poi_category({"amenity": "hospital"}) == "medical"
    assert poi_category({"amenity": "school"}) == "education"
    assert poi_category({"railway": "station"}) == "transit"
    assert poi_category({"shop": "supermarket"}) == "commercial"
    assert poi_category({"office": "company"}) == "office"
    assert ADC_TO_ZONE[110101] == "BJ_DONGCHENG"


def test_osm_elements_are_deduplicated_across_source_patterns(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(context_builder, "RAW", tmp_path)
    element = {"type": "node", "id": 42, "lat": 40.0, "lon": 116.0, "tags": {"amenity": "school"}}
    for name in ("first.json", "second.json"):
        (tmp_path / name).write_text(json.dumps({"elements": [element]}), encoding="utf-8")

    seen = set()
    assert len(list(context_builder.iter_osm_elements("first.json", seen))) == 1
    assert len(list(context_builder.iter_osm_elements("second.json", seen))) == 0


def test_low_elevation_beijing_zone_is_not_inferred_as_coastal():
    zone = UrbanZone(
        zone_id="BJ_LOW_TEST",
        name="Low elevation test",
        latitude=39.8,
        longitude=116.4,
        area_sqkm=10.0,
        population=10000.0,
        gdp_per_capita=None,
        elevation_m=5.0,
        is_coastal=False,
        attribute_provenance={"hazard_exposure": "registered"},
    )
    inland = compute_zone_hazard_intensity(HazardType.RAIN_STORM, zone, 0.85)
    zone.is_coastal = True
    coastal = compute_zone_hazard_intensity(HazardType.RAIN_STORM, zone, 0.85)
    assert inland < coastal
    assert inland == 0.85 * (0.50 + 0.35 * 0.90 + 0.05)
