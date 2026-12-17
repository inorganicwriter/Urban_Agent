"""Converts an offline OSM PBF extract to the POI and road JSON schemas."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import osmium

from urban_resilience.config import ProjectPaths
from urban_resilience.fileio import write_text_atomic


def poi_category(tags: Dict[str, Any]) -> str | None:
    """Coarse POI category of an OSM element (None = not a POI of interest).

    This decides which POIs are extracted at all, and so defines the ``b_osm_poi_*`` and ``b_osm_transit_stops``
    features: selected amenities, any shop or office, railway stations/halts/tram stops, bus stops and public-transport
    elements. Tourism and leisure POIs and stand-alone subway entrances are not extracted. The definition is frozen
    with the pre-registered features (the 2026 test results without the LLM were computed with it); a broader POI set
    would be an exploratory sensitivity analysis, never a silent change (addendum of 2026-12-15).
    """
    amenity, shop, office = tags.get("amenity", ""), tags.get("shop", ""), tags.get("office", "")
    railway, highway, public_transport = tags.get("railway", ""), tags.get("highway", ""), tags.get("public_transport", "")
    if amenity in ("hospital", "clinic", "doctors", "pharmacy"):
        return "medical"
    if amenity in ("school", "university", "college", "kindergarten", "library"):
        return "education"
    if amenity in ("restaurant", "cafe", "fast_food", "food_court", "bar", "pub"):
        return "food"
    if (
        railway in ("station", "halt", "tram_stop")
        or highway == "bus_stop"
        or public_transport in ("station", "platform", "stop_position")
    ):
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


class BeijingOSMHandler(osmium.SimpleHandler):
    def __init__(self) -> None:
        super().__init__()
        self.poi: List[Dict[str, Any]] = []
        self.roads: List[Dict[str, Any]] = []

    def node(self, node: osmium.osm.Node) -> None:
        tags = dict(node.tags)
        category = poi_category(tags)
        if category:
            self.poi.append({
                "type": "node",
                "id": node.id,
                "lat": node.location.lat,
                "lon": node.location.lon,
                "tags": tags,
            })

    def way(self, way: osmium.osm.Way) -> None:
        tags = dict(way.tags)
        coordinates = [
            {"lat": node.location.lat, "lon": node.location.lon}
            for node in way.nodes
            if node.location
        ]
        if not coordinates:
            return
        center_lat = sum(point["lat"] for point in coordinates) / len(coordinates)
        center_lon = sum(point["lon"] for point in coordinates) / len(coordinates)
        base = {
            "type": "way",
            "id": way.id,
            "center": {"lat": center_lat, "lon": center_lon},
            "tags": tags,
        }
        if poi_category(tags):
            self.poi.append(base)
        if "highway" in tags or "railway" in tags or "public_transport" in tags:
            self.roads.append({**base, "geometry": coordinates})


def convert_geofabrik_beijing_pbf() -> None:
    raw = ProjectPaths.DATA_DIR / "beijing_sources" / "raw"
    source = raw / "beijing_geofabrik.osm.pbf"
    handler = BeijingOSMHandler()
    handler.apply_file(
        source,
        locations=True,
        filters=[osmium.filter.KeyFilter("amenity", "shop", "office", "railway", "highway", "public_transport")],
    )
    with osmium.io.Reader(source) as reader:
        header = reader.header()
        metadata = {
            key: header.get(key)
            for key in ("osmosis_replication_timestamp", "osmosis_replication_sequence_number", "osmosis_replication_base_url")
        }
    write_text_atomic(raw / "osm_geofabrik_metadata.json", json.dumps(metadata, ensure_ascii=False, indent=2))
    for kind, elements in (("poi", handler.poi), ("roads", handler.roads)):
        target = raw / f"osm_{kind}_geofabrik_beijing_current.json"
        write_text_atomic(target, json.dumps({"elements": elements}, ensure_ascii=False))
        print(f"Wrote {target}: {len(elements)} elements")


if __name__ == "__main__":
    convert_geofabrik_beijing_pbf()
