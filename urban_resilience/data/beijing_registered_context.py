"""Loads the fully built Beijing district context when public data are available."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import geopandas as gpd
import numpy as np
import pandas as pd

from urban_resilience.data.beijing_loader import DISTRICTS, _haversine
from urban_resilience.types import UrbanContext, UrbanZone


def load_registered_context(context_dir: Path) -> UrbanContext:
    attributes_path = context_dir / "district_attributes.json"
    boundaries_path = context_dir / "districts.geojson"
    attributes = json.loads(attributes_path.read_text(encoding="utf-8"))
    boundaries = gpd.read_file(boundaries_path)
    centroids = boundaries.to_crs("EPSG:32650").geometry.centroid.to_crs("EPSG:4326")
    centers = {
        feature.zone_id: (centroid.x, centroid.y)
        for feature, centroid in zip(boundaries.itertuples(), centroids)
    }
    names = {zone_id: name for zone_id, name, _, _ in DISTRICTS}
    zones: Dict[str, UrbanZone] = {}
    for zone_id, values in attributes.items():
        longitude, latitude = centers[zone_id]
        provenance = dict(values["provenance"])
        provenance["hazard_exposure"] = "derived_from_registered_static_attributes"
        provenance.setdefault("gdp", "official_district_table_required")
        provenance.setdefault("terrain_relief", "unavailable")
        zones[zone_id] = UrbanZone(
            zone_id=zone_id,
            name=names[zone_id],
            latitude=latitude,
            longitude=longitude,
            area_sqkm=values["area_sqkm"],
            population=values["population"],
            gdp_per_capita=values.get("gdp_per_capita"),
            poi_counts=values["poi_counts"],
            land_use_mix=values["land_use_mix"],
            road_density_km_per_sqkm=values["road_density_km_per_sqkm"],
            transit_stop_count=values["transit_stop_count"],
            elevation_m=values["elevation_m"],
            drainage_capacity=values["drainage_capacity"],
            is_coastal=False,
            mean_slope_deg=values.get("mean_slope_deg"),
            steep_terrain_ratio=values.get("steep_terrain_ratio"),
            attribute_provenance=provenance,
        )

    boundaries_by_id = boundaries.set_index("zone_id").loc[list(attributes)]
    metric = boundaries_by_id.to_crs("EPSG:32650")
    zone_ids = list(attributes)
    distances = np.zeros((len(zone_ids), len(zone_ids)))
    for i, first in enumerate(zone_ids):
        lon1, lat1 = centers[first]
        for j, second in enumerate(zone_ids):
            lon2, lat2 = centers[second]
            distances[i, j] = _haversine(lon1, lat1, np.array([lon2]), np.array([lat2]))[0]
    distance_df = pd.DataFrame(distances, index=zone_ids, columns=zone_ids)
    adjacency = {zone_id: [] for zone_id in zone_ids}
    for first in zone_ids:
        geom_first = metric.geometry.loc[first]
        for second in zone_ids:
            if first != second and geom_first.touches(metric.geometry.loc[second]):
                adjacency[first].append(second)

    route_zones: Dict[str, set] = {}
    for zone_id, values in attributes.items():
        for route in values["transit_lines"]:
            route_zones.setdefault(route, set()).add(zone_id)
    transit_lines = [
        {"line_name": route, "zones": sorted(zones)}
        for route, zones in sorted(route_zones.items())
    ]
    from urban_resilience.data.beijing_research_assets import load_static_research_assets

    research_assets = load_static_research_assets()
    return UrbanContext(
        city_name="Beijing",
        zones=zones,
        road_adjacency=adjacency,
        transit_lines=transit_lines,
        zone_distance_matrix=distance_df,
        research_assets=research_assets,
        provenance={
            "spatial_mapping": "district_boundary_area_intersection_with_approximate_500m_squares",
            "road_adjacency": "shared_district_boundaries_and_osm_network",
            "static_attributes": {
                zone_id: values["provenance"] for zone_id, values in attributes.items()
            },
            "research_asset_sources": research_assets["sources"],
            "rainwater_district_count": len(research_assets["rainwater_utilization"]),
            "flood_risk_background_district_count": len(research_assets["flood_risk_background"]),
            "zone_count": len(zones),
        },
    )
