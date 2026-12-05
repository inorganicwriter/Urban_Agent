"""Resumable, small-tile historical OSM downloader for Beijing events."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Iterable

from prepare_beijing_data import RAW, bbox, read_json

ENDPOINTS = [
    "https://maps.mail.ru/osm/tools/overpass/api/interpreter",
    "https://overpass.osm.ch/api/interpreter",
]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_tiles(south: float, west: float, north: float, east: float, grid: int) -> Iterable[Dict[str, Any]]:
    for i in range(grid):
        for j in range(grid):
            yield {
                "i": i,
                "j": j,
                "south": south + i * (north - south) / grid,
                "west": west + j * (east - west) / grid,
                "north": south + (i + 1) * (north - south) / grid,
                "east": west + (j + 1) * (east - west) / grid,
            }


def query(tile: Dict[str, Any], kind: str, date: str) -> str:
    bounds = f"{tile['south']},{tile['west']},{tile['north']},{tile['east']}"
    if kind == "roads":
        body = f'way["highway"]({bounds});way["railway"]({bounds});'
        output = "geom"
    else:
        body = (
            f'nwr["amenity"]({bounds});nwr["shop"]({bounds});nwr["office"]({bounds});nwr["public_transport"]({bounds});'
        )
        output = "center"
    return f'[out:json][date:"{date}"][timeout:120];({body});out {output};'


def download_tile(query_text: str, target: Path, endpoint: str, timeout: int = 120) -> None:
    request = urllib.request.Request(
        endpoint,
        data=urllib.parse.urlencode({"data": query_text}).encode(),
        headers={"User-Agent": "UrbanResilienceResearch/1.0", "Connection": "close"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        payload = response.read()
    parsed = json.loads(payload)
    if not isinstance(parsed.get("elements"), list):
        raise ValueError(f"Invalid Overpass response for {target}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)


def merge_tiles(tile_paths: list[Path], target: Path) -> Dict[str, Any]:
    elements: Dict[tuple[str, int], Dict[str, Any]] = {}
    for path in tile_paths:
        for element in read_json(path)["elements"]:
            elements[(element["type"], element["id"])] = element
    target.write_text(json.dumps({"elements": list(elements.values())}, ensure_ascii=False), encoding="utf-8")
    return {"element_count": len(elements), "sha256": sha256(target)}


def download_event(event_id: str, date: str, grid: int = 4, only: int | None = None) -> int:
    pending = 0
    output_dir = RAW / "historical" / event_id
    output_dir.mkdir(parents=True, exist_ok=True)
    features = read_json(RAW / "beijing_districts_datav.geojson")["features"]
    for feature in features:
        adcode = feature["properties"]["adcode"]
        if only is not None and adcode != only:
            continue
        south, west, north, east = bbox(feature)
        south, west, north, east = south - 0.01, west - 0.01, north + 0.01, east + 0.01
        for kind in ("roads", "poi"):
            full_path = output_dir / f"osm_{kind}_{adcode}.json"
            if full_path.is_file():
                print(f"SKIP complete {adcode} {kind}", flush=True)
                continue
            pending += 1
            status_path = output_dir / f"status_{kind}_{adcode}.json"
            status = read_json(status_path) if status_path.is_file() else {"tiles": {}}
            for tile in make_tiles(south, west, north, east, grid):
                i, j = tile["i"], tile["j"]
                key = f"{i}_{j}"
                target = output_dir / f"osm_{kind}_{adcode}_grid{grid}_{i}_{j}.json"
                if target.is_file():
                    status["tiles"][key] = {"status": "complete", "file": target.name, "sha256": sha256(target)}
                    continue
                status["tiles"][key] = {"status": "downloading", "file": target.name}
                status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
                for attempt, delay in enumerate((60, 300, 900)):
                    endpoint = ENDPOINTS[(i * grid + j + attempt) % len(ENDPOINTS)]
                    try:
                        download_tile(query(tile, kind, date), target, endpoint)
                        status["tiles"][key] = {"status": "complete", "file": target.name, "sha256": sha256(target)}
                        print(f"DOWNLOADED {adcode} {kind} {key}", flush=True)
                        break
                    except Exception as exc:
                        if attempt == 2:
                            status["tiles"][key] = {"status": "failed", "file": target.name, "error": str(exc)}
                            print(f"FAILED {adcode} {kind} {key}: {exc}", flush=True)
                        else:
                            print(f"BACKOFF {adcode} {kind} {key}: {delay}s after {exc}", flush=True)
                            time.sleep(delay)
                status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
                time.sleep(1)
            complete_tiles = [entry for entry in status["tiles"].values() if entry["status"] == "complete"]
            if len(complete_tiles) == grid * grid and not full_path.exists():
                tile_paths = [output_dir / entry["file"] for entry in complete_tiles]
                merged = merge_tiles(tile_paths, full_path)
                status["merged"] = merged
                status_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"MERGED {adcode} {kind}: {merged['element_count']}", flush=True)
    return pending


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("event_id")
    parser.add_argument("date", help="Historical timestamp such as 2024-06-06T00:00:00Z")
    parser.add_argument("--grid", type=int, default=4, choices=[2, 4, 8])
    parser.add_argument("--only", type=int)
    parser.add_argument("--watch", action="store_true", help="Keep retrying failed tiles until all are complete")
    parser.add_argument("--retry-delay", type=int, default=60, help="Seconds between watch rounds")
    args = parser.parse_args()
    if args.watch:
        while True:
            pending = download_event(args.event_id, args.date, grid=args.grid, only=args.only)
            if pending == 0:
                print("ALL REQUESTED DATA COMPLETE", flush=True)
                break
            print(f"WATCH: {pending} district-layer(s) incomplete; retry in {args.retry_delay}s", flush=True)
            time.sleep(args.retry_delay)
    else:
        download_event(args.event_id, args.date, grid=args.grid, only=args.only)


if __name__ == "__main__":
    main()
