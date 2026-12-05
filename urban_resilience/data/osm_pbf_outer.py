"""Extracts outer Beijing districts from a national OSM PBF extract."""

from __future__ import annotations

import json
from typing import Any, Dict, List

import osmium

from prepare_beijing_data import RAW, bbox, read_json, write_json
from urban_resilience.data.beijing_context_builder import poi_category

OUTER = (110116, 110117, 110118, 110119)


class OuterOSMHandler(osmium.SimpleHandler):
    def __init__(self, bounds: List[tuple[float, float, float, float]]) -> None:
        super().__init__()
        self.bounds = bounds
        self.poi: List[Dict[str, Any]] = []
        self.roads: List[Dict[str, Any]] = []

    def inside(self, lon: float, lat: float) -> bool:
        return any(south <= lat <= north and west <= lon <= east for south, west, north, east in self.bounds)

    def way(self, way: osmium.osm.Way) -> None:
        tags = dict(way.tags)
        category = poi_category(tags)
        is_network = "highway" in tags or "railway" in tags or "public_transport" in tags
        if not category and not is_network:
            return
        coordinates = [
            {"lat": node.location.lat, "lon": node.location.lon}
            for node in way.nodes
            if node.location
        ]
        if not coordinates or not any(self.inside(point["lon"], point["lat"]) for point in coordinates):
            return
        center_lat = sum(point["lat"] for point in coordinates) / len(coordinates)
        center_lon = sum(point["lon"] for point in coordinates) / len(coordinates)
        base = {
            "type": "way",
            "id": way.id,
            "center": {"lat": center_lat, "lon": center_lon},
            "tags": tags,
        }
        if poi_category(tags) and self.inside(center_lon, center_lat):
            self.poi.append(base)
        if "highway" in tags or "railway" in tags or "public_transport" in tags:
            self.roads.append({**base, "geometry": coordinates})

    def node(self, node: osmium.osm.Node) -> None:
        if not self.inside(node.location.lon, node.location.lat):
            return
        tags = dict(node.tags)
        if poi_category(tags):
            self.poi.append({
                "type": "node",
                "id": node.id,
                "lat": node.location.lat,
                "lon": node.location.lon,
                "tags": tags,
            })


def convert_outer_pbf() -> None:
    source = RAW / "beijing_districts_datav.geojson"
    bounds = [bbox(feature) for feature in read_json(source)["features"] if feature["properties"]["adcode"] in OUTER]
    with osmium.io.Reader(RAW / "china-latest.osm.pbf") as reader:
        header = reader.header()
        write_json(RAW / "osm_outer_pbf_metadata.json", {
            key: header.get(key)
            for key in ("osmosis_replication_timestamp", "osmosis_replication_sequence_number", "osmosis_replication_base_url")
        })
    handler = OuterOSMHandler(bounds)
    handler.apply_file(
        RAW / "china-latest.osm.pbf",
        locations=True,
        filters=[osmium.filter.KeyFilter("amenity", "shop", "office", "railway", "highway", "public_transport")],
    )
    for kind, elements in (("poi", handler.poi), ("roads", handler.roads)):
        target = RAW / f"osm_{kind}_outer_pbf_current.json"
        target.write_text(json.dumps({"elements": elements}, ensure_ascii=False), encoding="utf-8")
        print(f"Wrote {target}: {len(elements)} elements")


if __name__ == "__main__":
    convert_outer_pbf()
