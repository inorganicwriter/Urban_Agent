"""Event-aligned Beijing contexts built from registered historical Overpass extracts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from pyproj import Transformer
from shapely.geometry import LineString, Point
from shapely.ops import transform

from urban_resilience.config import ProjectPaths
from urban_resilience.data.beijing_context_builder import (
    METRIC_CRS,
    load_districts,
    osm_point,
    poi_category,
)
from urban_resilience.data.beijing_registered_context import load_registered_context
from urban_resilience.types import UrbanContext


POI_CATEGORIES = ("office", "commercial", "food", "residential", "transit", "medical", "education")


def find_historical_registry(event_id: str) -> Optional[Path]:
    raw = ProjectPaths.DATA_DIR / "beijing_sources" / "raw"
    for path in sorted(raw.glob("historical_osm_*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload.get("event_id") == event_id:
            return path
    return None


def _historical_statistics(registry_path: Path) -> Dict[str, Dict[str, Any]]:
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    raw = registry_path.parent
    districts = load_districts().to_crs(METRIC_CRS)
    projector = Transformer.from_crs("EPSG:4326", METRIC_CRS, always_xy=True).transform
    output = {}
    for feature in districts.itertuples():
        zone_id = feature.zone_id
        adcode = str(feature.adcode)
        road_record = registry["roads"].get(adcode)
        poi_record = registry["pois"].get(adcode)
        if not road_record or not poi_record:
            raise ValueError(f"Historical OSM registry lacks {zone_id}: {registry_path}")
        road_path = raw / Path(road_record["file"])
        poi_path = raw / Path(poi_record["file"])
        if not road_path.is_file() or not poi_path.is_file():
            raise FileNotFoundError(f"Historical OSM files missing for {zone_id}: {road_path}, {poi_path}")

        road_payload = json.loads(road_path.read_text(encoding="utf-8"))
        road_length = 0.0
        routes = set()
        seen_roads = set()
        for element in road_payload.get("elements", []):
            key = (element.get("type"), element.get("id"))
            if key in seen_roads:
                continue
            seen_roads.add(key)
            geometry = element.get("geometry") or []
            if len(geometry) < 2:
                continue
            line = transform(projector, LineString([(point["lon"], point["lat"]) for point in geometry]))
            tags = element.get("tags", {})
            if "highway" in tags:
                road_length += line.intersection(feature.geometry).length / 1000.0
            if tags.get("railway") in ("rail", "subway", "light_rail") and line.intersects(feature.geometry):
                routes.add(tags.get("name") or tags.get("ref") or f"rail_{element['id']}")

        counts = {category: 0 for category in POI_CATEGORIES}
        seen_pois = set()
        poi_payload = json.loads(poi_path.read_text(encoding="utf-8"))
        for element in poi_payload.get("elements", []):
            key = (element.get("type"), element.get("id"))
            if key in seen_pois:
                continue
            seen_pois.add(key)
            category = poi_category(element.get("tags", {}))
            point = osm_point(element)
            if category and point:
                metric_point = Point(*projector(point.x, point.y))
                if metric_point.within(feature.geometry):
                    counts[category] += 1
        output[zone_id] = {
            "poi_counts": counts,
            "poi_total": sum(counts.values()),
            "road_length_km": road_length,
            "transit_routes": sorted(routes),
        }
    return output


def load_historical_context(event_id: str) -> UrbanContext:
    registry_path = find_historical_registry(event_id)
    context = load_registered_context(ProjectPaths.DATA_DIR / "beijing_context")
    if registry_path is None:
        context.provenance["historical_osm_status"] = "unavailable_current_snapshot_retained"
        return context

    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    import hashlib

    fingerprint = hashlib.sha256(registry_path.read_bytes()).hexdigest()[:12]
    cache_path = registry_path.with_name(f"{registry_path.stem}_{fingerprint}_district_metrics.json")
    if cache_path.is_file():
        statistics = json.loads(cache_path.read_text(encoding="utf-8"))
    else:
        statistics = _historical_statistics(registry_path)
        cache_path.write_text(json.dumps(statistics, ensure_ascii=False, indent=2), encoding="utf-8")
    route_zones: Dict[str, set] = {}
    for zone_id, stats in statistics.items():
        zone = context.zones[zone_id]
        counts = stats["poi_counts"]
        zone.poi_counts = counts
        zone.land_use_mix = {
            key: value / max(stats["poi_total"], 1)
            for key, value in counts.items()
        }
        zone.road_density_km_per_sqkm = stats["road_length_km"] / max(zone.area_sqkm, 1e-9)
        zone.transit_stop_count = counts["transit"]
        zone.attribute_provenance.update({
            "functional": "osm_historical_poi_coverage_limited",
            "roads": "osm_historical_road_geometry",
            "transit": "osm_historical_poi_and_rail_geometry",
        })
        for route in stats["transit_routes"]:
            route_zones.setdefault(route, set()).add(zone_id)

    context.transit_lines = [
        {"line_name": route, "zones": sorted(zones)}
        for route, zones in sorted(route_zones.items())
    ]
    context.provenance.update({
        "historical_osm_status": "event_aligned_historical_overpass_active",
        "historical_osm_registry": str(registry_path),
        "historical_osm_query_date": registry["query_date"],
        "historical_osm_event_id": event_id,
    })
    context.research_assets["historical_osm"] = {
        "event_id": event_id,
        "query_date": registry["query_date"],
        "registry": str(registry_path),
        "district_metrics_cache": str(cache_path),
        "road_status": registry.get("road_status", "registered"),
        "poi_status": registry.get("poi_status", "registered"),
        "limitations": registry.get("limitations", []),
    }
    return context


def register_downloaded_historical_context(event_id: str, query_date: str) -> Path:
    """Registers completed district layers produced by prepare_beijing_historical_osm.py."""
    import hashlib

    raw = ProjectPaths.DATA_DIR / "beijing_sources" / "raw"
    source = raw / "historical" / event_id
    districts = load_districts()
    roads = {}
    pois = {}
    for feature in districts.itertuples():
        adcode = str(feature.adcode)
        for kind, target in (("roads", roads), ("poi", pois)):
            path = source / f"osm_{kind}_{adcode}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Historical {kind} layer is incomplete for {feature.zone_id}: {path}")
            payload = json.loads(path.read_text(encoding="utf-8"))
            target[adcode] = {
                "status": "complete",
                "file": str(path.relative_to(raw)),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "element_count": len(payload.get("elements", [])),
            }
    payload = {
        "event_id": event_id,
        "query_date": query_date,
        "source": "OpenStreetMap via Overpass API historical queries",
        "license": "ODbL-1.0",
        "road_status": "complete_16_districts",
        "poi_status": "complete_16_districts",
        "roads": roads,
        "pois": pois,
        "limitations": [
            "Downloaded in district tiles and deduplicated by element type and id",
            "Road lengths are clipped to district boundaries during context construction",
        ],
    }
    date_key = query_date[:10].replace("-", "")
    target = raw / f"historical_osm_{date_key}.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return target
