"""Builds Beijing district boundaries and registered static attributes from public data."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Iterable

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import rasterio.mask
from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.ops import transform

from urban_resilience.config import ProjectPaths
from urban_resilience.data.beijing_loader import DISTRICTS

RAW = ProjectPaths.DATA_DIR / "beijing_sources" / "raw"
OUTPUT = ProjectPaths.DATA_DIR / "beijing_context"
METRIC_CRS = "EPSG:32650"
ADC_TO_ZONE = {
    110101: "BJ_DONGCHENG",
    110102: "BJ_XICHENG",
    110105: "BJ_CHAOYANG",
    110106: "BJ_FENGTAI",
    110107: "BJ_SHIJINGSHAN",
    110108: "BJ_HAIDIAN",
    110109: "BJ_MENTOUGOU",
    110111: "BJ_FANGSHAN",
    110112: "BJ_TONGZHOU",
    110113: "BJ_SHUNYI",
    110114: "BJ_CHANGPING",
    110115: "BJ_DAXING",
    110116: "BJ_HUAIROU",
    110117: "BJ_PINGGU",
    110118: "BJ_MIYUN",
    110119: "BJ_YANQING",
}


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_districts() -> gpd.GeoDataFrame:
    source = RAW / "beijing_districts_datav.geojson"
    districts = gpd.read_file(source)
    districts["zone_id"] = districts.adcode.map(ADC_TO_ZONE)
    if districts.zone_id.isna().any() or len(districts) != 16:
        raise ValueError("Expected exactly 16 recognized Beijing districts")
    names = {zone_id: name for zone_id, name, _, _ in DISTRICTS}
    districts["name_en"] = districts.zone_id.map(names)
    districts = districts.set_crs("EPSG:4326", allow_override=True)
    return districts[["zone_id", "name_en", "adcode", "geometry"]]


def build_grid_weights(districts: gpd.GeoDataFrame) -> pd.DataFrame:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    coordinates = pd.read_csv(
        ProjectPaths.DATA_DIR / "AI_Resilience" / "北京市500m网格流入量及OD汇总数据" / "beijing_grid500_coordinate.txt",
        sep="\t",
    )
    grid = gpd.GeoDataFrame(
        coordinates[["geoid_500"]].copy(),
        geometry=gpd.points_from_xy(coordinates.longitude, coordinates.latitude),
        crs="EPSG:4326",
    ).to_crs(METRIC_CRS)
    grid["geometry"] = grid.geometry.buffer(250.0, cap_style=3)
    joined = gpd.overlay(grid, districts.to_crs(METRIC_CRS), how="intersection")
    joined["weight"] = joined.geometry.area
    totals = joined.groupby("geoid_500").weight.transform("sum")
    joined["weight"] = joined.weight / totals
    weights = joined[["geoid_500", "zone_id", "weight"]].rename(columns={
        "geoid_500": "source_zone_id",
        "zone_id": "model_zone_id",
    })
    weights.to_csv(OUTPUT / "grid_to_district_weights.csv", index=False)
    return weights


def raster_zone_stats(path: Path, districts: gpd.GeoDataFrame, kind: str) -> Dict[str, Dict[str, float]]:
    output: Dict[str, Dict[str, float]] = {}
    with rasterio.open(path) as source:
        for feature in districts.to_crs(source.crs).itertuples():
            try:
                values, _ = rasterio.mask.mask(source, [feature.geometry], crop=True, filled=False, all_touched=False)
            except ValueError as exc:
                if "do not overlap raster" not in str(exc):
                    raise
                continue
            array = values[0]
            valid = array.compressed() if np.ma.isMaskedArray(array) else np.asarray(array).ravel()
            valid = valid[np.isfinite(valid)]
            record = output.setdefault(feature.zone_id, {})
            if kind == "population":
                record["sum"] = record.get("sum", 0.0) + float(valid.sum())
            elif kind == "elevation" and valid.size:
                record["elevation_sum"] = record.get("elevation_sum", 0.0) + float(valid.sum())
                record["count"] = record.get("count", 0) + int(valid.size)
                record["low_count"] = record.get("low_count", 0) + int((valid < 50).sum())
    return output


# Copernicus GLO-30 is a surface model (DSM): at native 30m, building edges in the urban core read as
# cliffs. Block-averaging to ~150m before taking slope suppresses buildings but keeps valley/ridge relief.
SLOPE_BLOCK_PIXELS = 5
STEEP_SLOPE_DEGREES = 15.0
TERRAIN_PROVENANCE = "copernicus_dem_30m_block5_slope_derived"


def _block_mean(array: np.ndarray, block: int) -> np.ndarray:
    rows, cols = (array.shape[0] // block) * block, (array.shape[1] // block) * block
    trimmed = array[:rows, :cols]
    return trimmed.reshape(rows // block, block, cols // block, block).mean(axis=(1, 3))


def slope_degrees(elevation: np.ndarray, pixel_deg_x: float, pixel_deg_y: float, row_latitudes: np.ndarray) -> np.ndarray:
    """Slope in degrees for a geographic (EPSG:4326) elevation grid, with latitude-aware pixel spacing."""
    dy_m = abs(pixel_deg_y) * 110_574.0
    dx_m = abs(pixel_deg_x) * 111_320.0 * np.cos(np.radians(row_latitudes))[:, None]
    dz_dy, dz_dx = np.gradient(elevation)
    return np.degrees(np.arctan(np.hypot(dz_dx / dx_m, dz_dy / dy_m)))


def raster_zone_slope_stats(path: Path, districts: gpd.GeoDataFrame) -> Dict[str, Dict[str, float]]:
    """Accumulates per-district slope sums, valid counts and steep-pixel counts for one DEM tile."""
    from rasterio.features import geometry_mask
    from rasterio.transform import Affine

    output: Dict[str, Dict[str, float]] = {}
    with rasterio.open(path) as source:
        tile = source.read(1, masked=True).astype(float).filled(np.nan)
        tile_bounds = source.bounds
        block = SLOPE_BLOCK_PIXELS
        coarse = _block_mean(tile, block)
        transform_coarse = source.transform * Affine.scale(block, block)
        latitudes = transform_coarse.f + (np.arange(coarse.shape[0]) + 0.5) * transform_coarse.e
        slope = slope_degrees(coarse, transform_coarse.a, transform_coarse.e, latitudes)
        for feature in districts.to_crs(source.crs).itertuples():
            minx, miny, maxx, maxy = feature.geometry.bounds
            if maxx < tile_bounds.left or minx > tile_bounds.right or maxy < tile_bounds.bottom or miny > tile_bounds.top:
                continue
            inside = geometry_mask([feature.geometry], out_shape=slope.shape, transform=transform_coarse, invert=True)
            values = slope[inside & np.isfinite(slope)]
            if not values.size:
                continue
            record = output.setdefault(feature.zone_id, {"slope_sum": 0.0, "count": 0, "steep_count": 0})
            record["slope_sum"] += float(values.sum())
            record["count"] += int(values.size)
            record["steep_count"] += int((values >= STEEP_SLOPE_DEGREES).sum())
    return output


def build_terrain_attributes(districts: gpd.GeoDataFrame) -> Dict[str, Dict[str, float]]:
    """Per-district mean slope and share of steep terrain from the registered Copernicus DEM tiles."""
    totals: Dict[str, Dict[str, float]] = {}
    for path in sorted((RAW / "dem").glob("*.tif")):
        for zone_id, values in raster_zone_slope_stats(path, districts).items():
            target = totals.setdefault(zone_id, {"slope_sum": 0.0, "count": 0, "steep_count": 0})
            for key in target:
                target[key] += values[key]
    return {
        zone_id: {
            "mean_slope_deg": values["slope_sum"] / values["count"],
            "steep_terrain_ratio": values["steep_count"] / values["count"],
        }
        for zone_id, values in totals.items()
        if values["count"] > 0
    }


def augment_terrain_attributes() -> Dict[str, Dict[str, float]]:
    """Adds DEM-derived slope attributes to an existing district_attributes.json without a full rebuild."""
    path = OUTPUT / "district_attributes.json"
    attributes = json.loads(path.read_text(encoding="utf-8"))
    terrain = build_terrain_attributes(load_districts())
    for zone_id, record in attributes.items():
        _apply_terrain(record, terrain.get(zone_id))
    write_json(path, attributes)
    return terrain


def _apply_terrain(record: Dict[str, Any], terrain: Dict[str, float] | None) -> None:
    record["mean_slope_deg"] = None if terrain is None else terrain["mean_slope_deg"]
    record["steep_terrain_ratio"] = None if terrain is None else terrain["steep_terrain_ratio"]
    record.setdefault("provenance", {})["terrain_relief"] = "unavailable" if terrain is None else TERRAIN_PROVENANCE


def iter_osm_elements(pattern: str, seen: set | None = None) -> Iterable[Dict[str, Any]]:
    seen = set() if seen is None else seen
    for path in sorted(RAW.glob(pattern)):
        payload = json.loads(path.read_text(encoding="utf-8"))
        for element in payload.get("elements", []):
            key = element["type"], element["id"]
            if key not in seen:
                seen.add(key)
                yield element


def poi_category(tags: Dict[str, Any]) -> str | None:
    amenity = tags.get("amenity", "")
    shop = tags.get("shop", "")
    office = tags.get("office", "")
    railway = tags.get("railway", "")
    highway = tags.get("highway", "")
    public_transport = tags.get("public_transport", "")
    if amenity in ("hospital", "clinic", "doctors", "pharmacy"):
        return "medical"
    if amenity in ("school", "university", "college", "kindergarten", "library"):
        return "education"
    if amenity in ("restaurant", "cafe", "fast_food", "food_court", "bar", "pub"):
        return "food"
    if railway in ("station", "halt", "tram_stop") or highway == "bus_stop" or public_transport in ("station", "platform", "stop_position"):
        return "transit"
    if amenity in ("bus_station", "ferry_terminal", "aerodrome"):
        return "transit"
    if office or amenity in ("office", "coworking"):
        return "office"
    if amenity in ("marketplace", "bank", "mall") or shop:
        return "commercial"
    if amenity in ("residential", "apartments", "dormitory"):
        return "residential"
    return None


def osm_point(element: Dict[str, Any]) -> Point | None:
    if "lat" in element and "lon" in element:
        return Point(element["lon"], element["lat"])
    center = element.get("center")
    if center and "lat" in center and "lon" in center:
        return Point(center["lon"], center["lat"])
    return None


def build_poi_and_roads(districts: gpd.GeoDataFrame) -> Dict[str, Dict[str, Any]]:
    poi_rows = []
    poi_patterns = (
        "osm_poi_geofabrik_beijing_current.json",
        "osm_outer_poi_*_current.json",
        "osm_poi_outer_pbf_current.json",
    )
    poi_seen = set()
    for pattern in poi_patterns:
        for element in iter_osm_elements(pattern, poi_seen):
            category = poi_category(element.get("tags", {}))
            point = osm_point(element)
            if category and point:
                poi_rows.append({"category": category, "geometry": point})
    poi = gpd.GeoDataFrame(poi_rows, crs="EPSG:4326").to_crs(METRIC_CRS)
    poi = gpd.sjoin(poi, districts.to_crs(METRIC_CRS), how="left", predicate="within")
    records: Dict[str, Dict[str, Any]] = {}
    for zone_id in districts.zone_id:
        subset = poi[poi.zone_id == zone_id]
        counts = {category: int((subset.category == category).sum()) for category in (
            "office", "commercial", "food", "residential", "transit", "medical", "education"
        )}
        records[zone_id] = {
            "poi_counts": counts,
            "poi_total": int(sum(counts.values())),
        }

    lengths: Dict[str, float] = {zone_id: 0.0 for zone_id in districts.zone_id}
    routes: Dict[str, set] = {}
    metric_districts = districts.to_crs(METRIC_CRS)
    projector = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True).transform
    road_patterns = (
        "osm_roads_geofabrik_beijing_current.json",
        "osm_outer_roads_*_current.json",
        "osm_roads_outer_pbf_current.json",
    )
    road_seen = set()
    for pattern in road_patterns:
        for element in iter_osm_elements(pattern, road_seen):
            geometry = element.get("geometry")
            if not geometry:
                continue
            line = transform(projector, LineString([(point["lon"], point["lat"]) for point in geometry]))
            intersects = metric_districts.geometry.intersects(line)
            tags = element.get("tags", {})
            if tags.get("railway") in ("rail", "subway", "light_rail"):
                route_name = tags.get("name") or tags.get("ref") or f"rail_{element['id']}"
                routes.setdefault(route_name, set()).update(metric_districts.loc[intersects, "zone_id"].tolist())
            if "highway" in tags:
                for index in metric_districts.index[intersects]:
                    zone_id = metric_districts.loc[index, "zone_id"]
                    boundary = metric_districts.loc[index].geometry
                    lengths[zone_id] += line.intersection(boundary).length / 1000.0
    for zone_id in districts.zone_id:
        records[zone_id]["road_length_km"] = lengths[zone_id]
        records[zone_id]["transit_routes"] = sorted(
            name for name, zones in routes.items() if zone_id in zones
        )
    return records


def build_beijing_context() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    districts = load_districts()
    districts.to_file(OUTPUT / "districts.geojson", driver="GeoJSON")
    weights = build_grid_weights(districts)
    static = build_poi_and_roads(districts)

    population_by_year = {}
    for year in (2023, 2024):
        stats = raster_zone_stats(RAW / f"worldpop_chn_{year}_100m.tif", districts, "population")
        population_by_year[str(year)] = {zone_id: values["sum"] for zone_id, values in stats.items()}

    elevation: Dict[str, Dict[str, float]] = {}
    for path in sorted((RAW / "dem").glob("*.tif")):
        stats = raster_zone_stats(path, districts, "elevation")
        for zone_id, values in stats.items():
            target = elevation.setdefault(zone_id, {"elevation_sum": 0.0, "count": 0, "low_count": 0})
            for key in target:
                target[key] += values[key]

    terrain = build_terrain_attributes(districts)

    gdp_path = ProjectPaths.DATA_DIR / "beijing_sources" / "gdp_2023.json"
    gdp_registry = json.loads(gdp_path.read_text(encoding="utf-8")) if gdp_path.is_file() else {"districts": {}}
    gdp_districts = gdp_registry["districts"]
    rainwater_path = ProjectPaths.DATA_DIR / "beijing_sources" / "water_yearbook_2024_district_rainwater.csv"
    rainwater_by_zone = (
        pd.read_csv(rainwater_path).set_index("zone_id").to_dict("index")
        if rainwater_path.is_file()
        else {}
    )
    metric_districts = districts.to_crs(METRIC_CRS)
    areas = metric_districts.geometry.area / 1e6
    attributes = {}
    for index, feature in districts.iterrows():
        zone_id = feature.zone_id
        elev = elevation.get(zone_id, {"elevation_sum": 0.0, "count": 0, "low_count": 0})
        count = max(1, elev["count"])
        gdp = gdp_districts.get(zone_id, {})
        rainwater = rainwater_by_zone.get(zone_id, {})
        attributes[zone_id] = {
            "area_sqkm": float(areas.iloc[index]),
            "population": population_by_year["2024"][zone_id],
            "population_by_year": population_by_year,
            "gdp_2023_100m_cny": gdp.get("gdp_100m_cny"),
            "population_official_2023_10k": gdp.get("population_10k"),
            "gdp_per_capita": gdp.get("gdp_per_capita_cny"),
            "rainwater_facility_count_2024": rainwater.get("facility_count"),
            "rainwater_capacity_10k_m3_2024": rainwater.get("capacity_10k_m3"),
            "rainwater_utilization_10k_m3_2024": rainwater.get("utilization_10k_m3"),
            "elevation_m": elev["elevation_sum"] / count,
            "low_elevation_ratio": elev["low_count"] / count,
            "road_density_km_per_sqkm": static[zone_id]["road_length_km"] / max(areas.iloc[index], 1e-9),
            "transit_stop_count": static[zone_id]["poi_counts"]["transit"],
            "poi_counts": static[zone_id]["poi_counts"],
            "land_use_mix": {
                key: value / max(static[zone_id]["poi_total"], 1)
                for key, value in static[zone_id]["poi_counts"].items()
            },
            "transit_lines": static[zone_id]["transit_routes"],
            "drainage_capacity": None,
            "provenance": {
                "population": "worldpop_modeled_estimate_r2025a",
                "gdp": (
                    f"{gdp['source_level']}_{gdp['per_capita_method']}"
                    if gdp
                    else "official_district_table_required"
                ),
                "functional": (
                    "unavailable"
                    if static[zone_id]["poi_total"] == 0
                    else "osm_poi_composition_proxy_coverage_limited"
                ),
                "elevation": "copernicus_dem_30m",
                "roads": "unavailable" if static[zone_id]["road_length_km"] == 0 else "osm_current_coverage_limited",
                "transit": "osm_current_coverage_limited",
                "rainwater_utilization": "official_water_yearbook_2024_table27_not_drainage_capacity",
                "drainage": "aggregate_statistics_available_measured_district_capacity_unavailable",
                "grid_mapping": "district_boundary_area_intersection_with_approximate_500m_squares",
            },
        }
    for zone_id, record in attributes.items():
        _apply_terrain(record, terrain.get(zone_id))
    metadata_path = RAW / "osm_geofabrik_metadata.json"
    osm_metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
    write_json(OUTPUT / "district_attributes.json", attributes)
    write_json(OUTPUT / "source_quality.json", {
        "district_count": len(districts),
        "grid_mapping_rows": len(weights),
        "mapped_grid_count": int(weights.source_zone_id.nunique()),
        "unmapped_grid_count": int(61840 - weights.source_zone_id.nunique()),
        "worldpop_status": "r2025a_alpha_modeled_estimate",
        "osm_status": "current_coverage_limited_not_historical_snapshot",
        "historical_osm_registry": "data/beijing_sources/raw/historical_osm_20240519.json",
        "historical_osm_registries": [
            "data/beijing_sources/raw/historical_osm_20240519.json",
            "data/beijing_sources/raw/historical_osm_20240621.json"
        ],
        "historical_osm_status": "20240519_and_20240621_roads_poi_complete_16_districts_not_used_in_current_scenario",
        "osm_snapshot": osm_metadata,
        "osm_zero_poi_districts": [zone_id for zone_id, values in static.items() if values["poi_total"] == 0],
        "osm_zero_road_districts": [zone_id for zone_id, values in static.items() if values["road_length_km"] == 0],
        "mobility_status": "observed_verified_top10p_inflow_top30k_od_full_inflow_quality_blocked",
        "mobility_source_registry": "data/AI_Resilience/beijing_mobility_sources.json",
        "gdp_status": (
            f"official_{sum(record['source_level'] == 'official_document' for record in gdp_districts.values())}_"
            f"secondary_unverified_{sum(record['source_level'] == 'secondary_unverified' for record in gdp_districts.values())}"
        ),
        "gdp_registry": "data/beijing_sources/gdp_2023.json",
        "station_observation_status": "noaa_single_airport_station_registered_not_district_complete",
        "rainfall_open_data_status": "metadata_registered_download_requires_registered_account",
        "water_yearbook_registry": "data/beijing_sources/water_yearbook_2024.json",
        "water_yearbook_status": "official_2020_2024_precipitation_drainage_and_monitoring_statistics_registered",
        "event_rainfall_summary_registry": "data/beijing_sources/event_rainfall_summaries.json",
        "event_rainfall_summary_status": "20240519_city_mean_and_miyun_max_registered_not_hourly_or_district_complete",
        "flood_risk_map_registry": "data/beijing_sources/flood_risk_maps.json",
        "flood_risk_map_status": "official_2022_2024_maps_registered_not_event_impacts_or_drainage_capacity",
        "drainage_status": "official_city_aggregate_metrics_registered_district_capacity_unavailable",
        "reliable_news_registry": "data/beijing_sources/reliable_news_event_records.json",
        "physical_impacts_status": "media_corroborated_incident_and_reliable_news_records_not_citywide_complete",
        "official_warning_status": "public_ex_ante_warnings_registered",
        "quantitative_forecast_registry": "data/beijing_sources/quantitative_forecasts.json",
        "official_forecast_status": "quantitative_warnings_registered_grid_forecast_products_unavailable",
    })
    write_json(ProjectPaths.DATA_DIR / "beijing_sources" / "source_manifest.json", {
        "local_files": {
            path.name: file_sha256(path)
            for path in [
                RAW / "beijing_districts_datav.geojson",
                RAW / "worldpop_chn_2023_100m.tif",
                RAW / "worldpop_chn_2024_100m.tif",
                RAW / "beijing_geofabrik.osm.pbf",
                RAW / "china-latest.osm.pbf",
                RAW / "noaa" / "54511099999_2024.csv",
                *sorted((RAW / "dem").glob("*.tif")),
            ]
        },
        "worldpop": {
            "url": "https://data.humdata.org/dataset/worldpop-population-counts-2015-2030-chn",
            "release": "Global2 R2025A v1 alpha",
            "resolution": "100m",
            "crs": "EPSG:4326",
            "data_kind": "modeled_estimate",
            "doi": "10.5258/SOTON/WP00839",
        },
        "boundaries": {
            "url": "https://geo.datav.aliyun.com/areas_v3/bound/110000_full.json",
            "data_kind": "public_boundary_terms_pending",
        },
        "osm": {
            "url": "https://www.openstreetmap.org/copyright",
            "download_url": "https://download.geofabrik.de/asia/china/beijing-latest.osm.pbf",
            "fallback_download_url": "https://download.geofabrik.de/asia/china-latest.osm.pbf",
            "license": "ODbL-1.0",
            "snapshot": "current_not_historical",
            "snapshot_metadata": osm_metadata,
            "data_kind": "osm_coverage_limited",
        },
        "dem": {
            "url": "https://copernicus-dem-30m.s3.amazonaws.com/",
            "resolution": "30m",
            "data_kind": "observed_elevation_model",
        },
        "weather": {
            "url": "https://archive-api.open-meteo.com/v1/archive",
            "input_mode": "observed_hindcast",
            "data_kind": "reanalysis_observed_weather",
            "station_observations": "data/beijing_sources/noaa_hourly.json",
        },
        "official_sources": "data/beijing_sources/official_sources.json",
        "gdp": {
            "registry": "data/beijing_sources/gdp_2023.json",
            "year": 2023,
            "official_districts": sum(record["source_level"] == "official_document" for record in gdp_districts.values()),
            "secondary_unverified_districts": sum(record["source_level"] == "secondary_unverified" for record in gdp_districts.values()),
        },
    })


def validate_beijing_context() -> None:
    required = ["districts.geojson", "grid_to_district_weights.csv", "district_attributes.json", "source_quality.json"]
    for name in required:
        if not (OUTPUT / name).is_file():
            raise FileNotFoundError(OUTPUT / name)
    weights = pd.read_csv(OUTPUT / "grid_to_district_weights.csv")
    if weights.empty or weights.source_zone_id.nunique() == 0:
        raise ValueError("Grid-to-district mapping is empty")
    sums = weights.groupby("source_zone_id").weight.sum()
    if not np.allclose(sums.to_numpy(), 1.0, atol=1e-6):
        raise ValueError("Grid-to-district weights do not sum to one")
    attributes = json.loads((OUTPUT / "district_attributes.json").read_text(encoding="utf-8"))
    if len(attributes) != 16:
        raise ValueError("Expected 16 district attribute records")
    print(f"Validated Beijing context: {len(attributes)} districts, {len(weights)} grid mappings")
