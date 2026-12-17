"""OSM-derived built-environment features per 500 m cell (``b_osm_`` prefix).

OpenStreetMap coverage in China is incomplete (POIs and land-use polygons especially), so these are
coverage-limited proxies, used until surveyed POI / transit / building / EULUC data arrive. All coordinates are
WGS-84 and are converted to GCJ-02 before assignment to Gaode cells (see :mod:`static_features`).

* roads: ``b_osm_road_km_density`` (km per km^2), ``b_osm_major_road_share`` (motorway..secondary share);
* POIs: ``b_osm_poi_log_count``, ``b_osm_poi_entropy`` (category diversity), ``b_osm_transit_stops``, over the POIs
  that :func:`urban_resilience.data.osm_pbf.poi_category` extracts (selected amenities, shops, offices, stations and
  stops; no tourism or leisure POIs and no stand-alone subway entrances: a frozen definition);
* land use (``landuse``/``leisure``/``natural`` polygons rasterised at ~50 m): shares of residential,
  commercial, industrial, green and water land.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths
from urban_resilience.grid.static_features import CellAssigner

RAW = ProjectPaths.DATA_DIR / "beijing_sources" / "raw"
MAJOR = {"motorway", "motorway_link", "trunk", "trunk_link", "primary", "primary_link", "secondary", "secondary_link"}
ROADS = MAJOR | {"tertiary", "tertiary_link", "unclassified", "residential", "living_street", "service"}
LANDUSE_CLASSES = {
    "residential": {"landuse": {"residential"}},
    "commercial": {"landuse": {"commercial", "retail"}},
    "industrial": {"landuse": {"industrial"}},
    "green": {
        "landuse": {"forest", "grass", "meadow", "recreation_ground", "farmland", "orchard"},
        "leisure": {"park", "garden", "golf_course"},
        "natural": {"wood", "scrub", "grassland"},
    },
    "water": {"natural": {"water"}, "landuse": {"reservoir", "basin"}},
}


def _haversine_km(lon1, lat1, lon2, lat2):
    lon1, lat1, lon2, lat2 = map(np.radians, (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371.0 * 2 * np.arcsin(np.sqrt(a))


def road_features(cells: pd.DataFrame, path: Optional[Path] = None) -> pd.DataFrame:
    path = Path(path or RAW / "osm_roads_geofabrik_beijing_current.json")
    elements = json.loads(path.read_text(encoding="utf-8"))["elements"]
    mid_lon, mid_lat, length, major = [], [], [], []
    for element in elements:
        highway = element.get("tags", {}).get("highway")
        geometry = element.get("geometry")
        if highway not in ROADS or not geometry or len(geometry) < 2:
            continue
        lon = np.array([p["lon"] for p in geometry])
        lat = np.array([p["lat"] for p in geometry])
        seg = _haversine_km(lon[:-1], lat[:-1], lon[1:], lat[1:])
        mid_lon.append((lon[:-1] + lon[1:]) / 2)
        mid_lat.append((lat[:-1] + lat[1:]) / 2)
        length.append(seg)
        major.append(np.full(len(seg), highway in MAJOR))
    assigner = CellAssigner(cells)
    idx = assigner.assign(np.concatenate(mid_lon), np.concatenate(mid_lat))
    seg_len, seg_major = np.concatenate(length), np.concatenate(major)
    keep = idx >= 0
    total = np.bincount(idx[keep], weights=seg_len[keep], minlength=len(cells))
    major_len = np.bincount(idx[keep], weights=(seg_len * seg_major)[keep], minlength=len(cells))
    with np.errstate(all="ignore"):
        share = np.where(total > 0, major_len / total, 0.0)
    return pd.DataFrame({"b_osm_road_km_density": total / 0.25, "b_osm_major_road_share": share}, index=cells.index)


def _poi_category(tags: Dict[str, str]) -> Optional[str]:
    """Feature category of an extracted POI: ``transit``, ``amenity:<value>``, ``shop`` or ``office``.

    Every extracted POI has one of these (``osm_pbf.poi_category`` extracts nothing else, so tourism and leisure keys
    never decide a category). A subway entrance counts as transit only when it was extracted for another tag."""
    if (
        tags.get("public_transport")
        or tags.get("highway") == "bus_stop"
        or tags.get("railway") in ("station", "subway_entrance", "halt", "tram_stop")
    ):
        return "transit"
    for key in ("amenity", "shop", "office"):
        if key in tags:
            return f"{key}:{tags[key]}" if key == "amenity" else key
    return None


def poi_features(cells: pd.DataFrame, path: Optional[Path] = None) -> pd.DataFrame:
    path = Path(path or RAW / "osm_poi_geofabrik_beijing_current.json")
    elements = json.loads(path.read_text(encoding="utf-8"))["elements"]
    lon, lat, cats = [], [], []
    for element in elements:
        point = element if "lat" in element else element.get("center")
        category = _poi_category(element.get("tags", {}))
        if point is None or category is None:
            continue
        lon.append(point["lon"])
        lat.append(point["lat"])
        cats.append(category)
    idx = CellAssigner(cells).assign(np.asarray(lon), np.asarray(lat))
    frame = pd.DataFrame({"cell": idx, "category": cats})
    frame = frame[frame.cell >= 0]
    transit = frame[frame.category == "transit"].groupby("cell").size()
    others = frame[frame.category != "transit"]
    counts = others.groupby("cell").size()
    by_cat = others.groupby(["cell", "category"]).size().unstack(fill_value=0)
    p = by_cat.div(by_cat.sum(axis=1), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        entropy = -(p * np.log(p.where(p > 0, 1))).sum(axis=1)
    out = pd.DataFrame(index=cells.index)
    positions = np.arange(len(cells))
    out["b_osm_poi_log_count"] = np.log1p(pd.Series(counts).reindex(positions, fill_value=0).to_numpy())
    out["b_osm_poi_entropy"] = pd.Series(entropy).reindex(positions, fill_value=0.0).to_numpy()
    out["b_osm_transit_stops"] = pd.Series(transit).reindex(positions, fill_value=0).to_numpy()
    return out


def _landuse_class(tags) -> Optional[str]:
    for name, rules in LANDUSE_CLASSES.items():
        for key, values in rules.items():
            if tags.get(key) in values:
                return name
    return None


def landuse_features(cells: pd.DataFrame, pbf: Optional[Path] = None, resolution_deg: float = 0.0005) -> pd.DataFrame:
    """Shares of each land-use class per cell, from OSM polygons rasterised on a ~50 m WGS-84 grid."""
    import osmium
    from rasterio import features as rio_features
    from rasterio.transform import from_origin
    from shapely import wkb

    pbf = Path(pbf or RAW / "beijing_geofabrik.osm.pbf")
    factory = osmium.geom.WKBFactory()
    shapes: Dict[str, list] = {name: [] for name in LANDUSE_CLASSES}

    class Handler(osmium.SimpleHandler):
        def area(self, area):  # noqa: D401 - osmium callback
            tags = {t.k: t.v for t in area.tags}
            name = _landuse_class(tags)
            if name is None:
                return
            try:
                shapes[name].append(wkb.loads(factory.create_multipolygon(area), hex=True))
            except Exception:  # noqa: BLE001 - broken OSM geometries are skipped, counted below
                skipped[0] += 1

    skipped = [0]
    Handler().apply_file(str(pbf), locations=True)
    assigner = CellAssigner(cells)
    west, south, east, north = assigner.wgs_bounds()
    width = int(np.ceil((east - west) / resolution_deg))
    height = int(np.ceil((north - south) / resolution_deg))
    transform = from_origin(west, north, resolution_deg, resolution_deg)
    lon = west + (np.arange(width) + 0.5) * resolution_deg
    lat = north - (np.arange(height) + 0.5) * resolution_deg
    grid_lon, grid_lat = np.meshgrid(lon, lat)
    cell_of_pixel = assigner.assign(grid_lon.ravel(), grid_lat.ravel())
    inside = cell_of_pixel >= 0
    pixels_per_cell = np.bincount(cell_of_pixel[inside], minlength=len(cells))
    out = pd.DataFrame(index=cells.index)
    for name, geoms in shapes.items():
        if geoms:
            mask = rio_features.rasterize(
                ((g, 1) for g in geoms), out_shape=(height, width), transform=transform, fill=0, dtype="uint8"
            ).ravel()
            hits = np.bincount(cell_of_pixel[inside], weights=mask[inside], minlength=len(cells))
        else:
            hits = np.zeros(len(cells))
        with np.errstate(all="ignore"):
            out[f"b_osm_landuse_{name}"] = np.where(pixels_per_cell > 0, hits / pixels_per_cell, 0.0)
    out.attrs["skipped_geometries"] = skipped[0]
    return out


def cell_osm_features(cells: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([road_features(cells), poi_features(cells), landuse_features(cells)], axis=1)
