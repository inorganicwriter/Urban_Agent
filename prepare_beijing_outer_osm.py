"""Downloads outer-district OSM data in small tiles without fabricating coverage."""

import time

from prepare_beijing_data import RAW, bbox, download, overpass, read_json, update_status

OUTER = (110116, 110117, 110118, 110119)


def tiled_queries(feature, layers):
    south, west, north, east = bbox(feature)
    for lat_index in range(2):
        for lon_index in range(2):
            tile_south = south + lat_index * (north - south) / 2 - 0.002
            tile_west = west + lon_index * (east - west) / 2 - 0.002
            tile_north = south + (lat_index + 1) * (north - south) / 2 + 0.002
            tile_east = west + (lon_index + 1) * (east - west) / 2 + 0.002
            bounds = f"{tile_south},{tile_west},{tile_north},{tile_east}"
            for layer in layers:
                if layer == "poi":
                    body = f'nwr["amenity"]({bounds});nwr["shop"]({bounds});nwr["office"]({bounds});nwr["public_transport"]({bounds});'
                else:
                    body = f'nwr["highway"]({bounds});nwr["railway"]({bounds});nwr["public_transport"]({bounds});'
                output = "center" if layer == "poi" else "geom"
                adcode = feature["properties"]["adcode"]
                target = RAW / f"osm_outer_{layer}_{adcode}_{lat_index}_{lon_index}_current.json"
                query = f"[out:json][timeout:180];({body});out {output};"
                yield target, query


def download_tiles():
    from concurrent.futures import ThreadPoolExecutor

    source = RAW / "beijing_districts_datav.geojson"
    features = [feature for feature in read_json(source)["features"] if feature["properties"]["adcode"] in OUTER]
    requests = [(target, query) for feature in features for target, query in tiled_queries(feature, ("poi", "roads"))]

    def fetch(item):
        target, query = item
        if target.exists():
            if read_json(target).get("elements"):
                print(f"Using existing {target}")
                return
            target.unlink()
        overpass(query, target, timeout=240)
        time.sleep(1)

    with ThreadPoolExecutor(max_workers=2) as executor:
        list(executor.map(fetch, requests))


def main():
    tile_error = None
    try:
        download_tiles()
    except Exception as exc:
        tile_error = str(exc)
        update_status("outer_osm_tiles", "partial", tile_error)

    pbf = RAW / "china-latest.osm.pbf"
    download(
        "https://download.geofabrik.de/asia/china-latest.osm.pbf",
        pbf,
        timeout=900,
        minimum_size=1_000_000_000,
    )
    from urban_resilience.data.osm_pbf_outer import convert_outer_pbf

    convert_outer_pbf()
    update_status(
        "outer_osm",
        "completed",
        {
            "tile_error": tile_error,
            "pbf_fallback": str(pbf),
            "coverage": "current_osm_not_historical_snapshot",
        },
    )


if __name__ == "__main__":
    main()
