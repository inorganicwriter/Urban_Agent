"""Downloads and builds Beijing research data without touching internal mobility files."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, Iterable
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "beijing_sources" / "raw"
CONTEXT = ROOT / "data" / "beijing_context"
STATUS = ROOT / "data" / "beijing_sources" / "download_status.json"
USER_AGENT = "UrbanResilienceResearch/1.0"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def update_status(item: str, status: str, detail: Any = None) -> None:
    current = read_json(STATUS) if STATUS.exists() else {}
    current[item] = {
        "status": status,
        "detail": detail,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(STATUS, current)


def download(url: str, target: Path, timeout: int = 240, minimum_size: int = 1) -> None:
    if target.exists() and target.stat().st_size >= minimum_size:
        print(f"Using existing {target}")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=timeout) as response, target.open("wb") as stream:
        while chunk := response.read(8 * 1024 * 1024):
            stream.write(chunk)
    print(f"Downloaded {target} ({target.stat().st_size} bytes)")


def overpass(query: str, target: Path, timeout: int = 240) -> None:
    if target.exists() and target.stat().st_size > 0:
        print(f"Using existing {target}")
        return
    endpoints = [
        "https://overpass-api.de/api/interpreter",
        "https://overpass.private.coffee/api/interpreter",
        "https://overpass.kumi.systems/api/interpreter",
    ]
    errors = []
    for endpoint in endpoints:
        try:
            request = urllib.request.Request(
                endpoint,
                data=urllib.parse.urlencode({"data": query}).encode(),
                headers={"User-Agent": USER_AGENT},
                method="POST",
            )
            with urllib.request.urlopen(request, timeout=timeout) as response:
                payload = response.read()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(payload)
            print(f"Downloaded {target} ({len(payload)} bytes)")
            return
        except Exception as exc:
            errors.append(f"{endpoint}: {exc}")
    raise RuntimeError("; ".join(errors))


def coordinates(geometry: Dict[str, Any]) -> Iterable[tuple[float, float]]:
    def walk(value: Any):
        if isinstance(value, list) and len(value) == 2 and all(isinstance(item, (int, float)) for item in value):
            yield value[0], value[1]
        elif isinstance(value, list):
            for item in value:
                yield from walk(item)

    yield from walk(geometry["coordinates"])


def bbox(feature: Dict[str, Any]) -> tuple[float, float, float, float]:
    points = list(coordinates(feature["geometry"]))
    lons = [point[0] for point in points]
    lats = [point[1] for point in points]
    return min(lats), min(lons), max(lats), max(lons)


def download_osm_layer(layer: str) -> None:
    source = RAW / "beijing_districts_datav.geojson"
    if not source.exists():
        download("https://geo.datav.aliyun.com/areas_v3/bound/110000_full.json", source)
    features = read_json(source)["features"]
    for feature in features:
        adcode = feature["properties"]["adcode"]
        south, west, north, east = bbox(feature)
        bounds = f"{south - 0.01},{west - 0.01},{north + 0.01},{east + 0.01}"
        if layer == "poi":
            body = f'nwr["amenity"]({bounds});nwr["shop"]({bounds});nwr["office"]({bounds});nwr["public_transport"]({bounds});'
        elif layer == "roads":
            body = f'nwr["highway"]({bounds});nwr["railway"]({bounds});nwr["public_transport"]({bounds});'
        else:
            raise ValueError(layer)
        output = "geom" if layer == "roads" else "center"
        query = f"[out:json][timeout:240];({body});out {output};"
        overpass(query, RAW / f"osm_{layer}_{adcode}_current.json")
        time.sleep(1)


def download_worldpop() -> None:
    base = "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A"
    for year in (2023, 2024):
        url = f"{base}/{year}/CHN/v1/100m/constrained/chn_pop_{year}_CN_100m_R2025A_v1.tif"
        download(url, RAW / f"worldpop_chn_{year}_100m.tif", timeout=600, minimum_size=800_000_000)


def download_dem() -> None:
    for lat in (39, 40, 41):
        for lon in (115, 116, 117):
            name = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM.tif"
            url = (
                "https://copernicus-dem-30m.s3.amazonaws.com/"
                f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM/{name}"
            )
            download(url, RAW / "dem" / name, timeout=240)


def download_weather() -> None:
    features = read_json(RAW / "beijing_districts_datav.geojson")["features"]
    for feature in features:
        adcode = feature["properties"]["adcode"]
        points = list(coordinates(feature["geometry"]))
        lon = sum(point[0] for point in points) / len(points)
        lat = sum(point[1] for point in points) / len(points)
        params = urllib.parse.urlencode(
            {
                "latitude": f"{lat:.6f}",
                "longitude": f"{lon:.6f}",
                "start_date": "2024-01-01",
                "end_date": "2024-07-07",
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,wind_speed_10m_max",
                "timezone": "Asia/Shanghai",
            }
        )
        download(
            f"https://archive-api.open-meteo.com/v1/archive?{params}", RAW / f"weather_daily_{adcode}.json", timeout=120
        )


def download_osm_pbf() -> None:
    from urban_resilience.data.osm_pbf import convert_geofabrik_beijing_pbf

    download(
        "https://download.geofabrik.de/asia/china/beijing-latest.osm.pbf",
        RAW / "beijing_geofabrik.osm.pbf",
        timeout=600,
        minimum_size=1_000_000,
    )
    convert_geofabrik_beijing_pbf()


def download_noaa() -> None:
    from urban_resilience.data.noaa_hourly import build_noaa_hourly

    download(
        "https://noaa-global-hourly-pds.s3.amazonaws.com/2024/54511099999.csv",
        RAW / "noaa" / "54511099999_2024.csv",
        timeout=180,
        minimum_size=1_000_000,
    )
    build_noaa_hourly()


def run_download() -> None:
    stages = {
        "worldpop": download_worldpop,
        "osm_pbf": download_osm_pbf,
        "outer_osm": lambda: __import__("prepare_beijing_outer_osm").main(),
        "dem": download_dem,
        "weather": download_weather,
        "noaa": download_noaa,
    }
    for name, function in stages.items():
        try:
            function()
            update_status(name, "completed")
        except Exception as exc:
            update_status(name, "failed", str(exc))
            print(f"FAILED {name}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-id", action="append", help="With build-events: build only this event (repeatable).")
    parser.add_argument(
        "command",
        choices=[
            "download",
            "build-context",
            "build-terrain",
            "build-grid-panel",
            "build-grid-expanded",
            "build-grid-precip",
            "build-grid-targets",
            "build-grid-features",
            "evaluate-grid",
            "evaluate-mechanisms",
            "run-test",
            "build-events",
            "build-controls",
            "validate",
            "all",
        ],
    )
    parser.add_argument(
        "--per-stratum", type=int, default=None, help="evaluate-mechanisms: cases per host event x truth"
    )
    parser.add_argument("--rehearsal", action="store_true", help="run-test: rehearse on the calibration events")
    parser.add_argument("--offline", action="store_true", help="run-test --rehearsal: scripted stand-in, no LLM calls")
    parser.add_argument("--yes", action="store_true", help="run-test: start the one-shot test run after the estimate")
    parser.add_argument("--areas", type=int, default=None, help="run-test: areas for the memory comparison")
    args = parser.parse_args()
    if args.command in ("download", "all"):
        run_download()
    if args.command in ("build-context", "all"):
        from urban_resilience.data.beijing_context_builder import build_beijing_context

        build_beijing_context()
    if args.command == "build-grid-expanded":
        from urban_resilience.grid.expanded import build_beijing_expanded_panel

        meta = build_beijing_expanded_panel()
        print(
            f"Expanded panel: units by scale {meta['units_by_scale']}, valid hours {meta['valid_hours']}, "
            f"imputed cell-steps {meta['imputed_cell_steps']}, invalid cell-steps {meta['invalid_cell_steps']}"
        )
    if args.command == "build-grid-precip":
        from urban_resilience.data.gridded_precip import download_gridded_precip

        print(f"Wrote {download_gridded_precip()}")
    if args.command == "evaluate-grid":
        from urban_resilience.grid.evaluation import GRID, calibration_config, evaluate

        result = evaluate(calibration_config(), GRID / "evaluation" / "calibration")
        from urban_resilience.grid.evaluation import _feature_context, combined_placebo_test, placebo_benchmark
        import json as _json

        ctx = _feature_context("expanded")
        benchmarks = [
            placebo_benchmark(e, "expanded", "cumulative_loss", "lightgbm", ctx) for e in result["eval_events"]
        ]
        placebo_result = {"benchmarks": benchmarks, "combined": combined_placebo_test(benchmarks)}
        (GRID / "evaluation" / "calibration" / "placebo_benchmark.json").write_text(
            _json.dumps(placebo_result, indent=2, default=float), encoding="utf-8"
        )
        print(f"Placebo-benchmarked H-A1 (lightgbm, excess_cumulative_loss): {placebo_result['combined']}")
        for label, test in result["tests"].items():
            print(
                f"{label}: delta_rho={test['mean_delta_rho']:+.3f} CI=[{test['ci95'][0]:+.3f}, {test['ci95'][1]:+.3f}] "
                f"p_holm={test['p_holm']:.3f} -> {test['decision']}{' (primary)' if test['primary'] else ''}"
            )
    if args.command == "evaluate-mechanisms":
        # E3 semi-synthetic test with the LLM agent; needs URBAN_LLM_API_KEY (and URBAN_LLM_BASE_URL/MODEL) set
        from urban_resilience.config import ProjectPaths
        from urban_resilience.grid.injection import run_llm_semi_synthetic
        from urban_resilience.grid.targets import load_grid_events
        from urban_resilience.llm.client import EnvironmentConfiguredLLMClient

        root = ProjectPaths.OUTPUTS_DIR / "grid" / "evaluation" / "calibration"
        report = run_llm_semi_synthetic(
            [e.event_id for e in load_grid_events()],
            lambda: EnvironmentConfiguredLLMClient(default_model="deepseek-chat"),
            root / "synthetic_llm",
            root / "synthetic",
            per_stratum=args.per_stratum or 20,
        )
        for name, s in report["policies"].items():
            print(
                f"{name}: macro_f1={s['macro_f1']:.3f} accuracy={s['accuracy']:.3f} false_alarm={s['false_alarm_rate']:.3f}"
            )
        print("LLM vs learned:", report["primary_llm_vs_learned"])
    if args.command == "run-test":
        # one-shot pre-registered test run (or its rehearsal); the API key is read from URBAN_LLM_API_KEY only
        import json as _json
        import os
        from urban_resilience.grid.test_run import ScriptedRuleClient, run_test
        from urban_resilience.llm.client import EnvironmentConfiguredLLMClient

        if args.offline and not args.rehearsal:
            parser.error("--offline is only allowed with --rehearsal")
        if args.offline:
            make_client, label = ScriptedRuleClient, "scripted-rule-client (offline)"
        else:
            make_client = lambda: EnvironmentConfiguredLLMClient(default_model="deepseek-chat")  # noqa: E731
            label = os.environ.get("URBAN_LLM_MODEL", "deepseek-chat")
        result = run_test(
            make_client,
            rehearsal=args.rehearsal,
            confirm=args.yes,
            per_stratum=args.per_stratum,
            memory_areas=args.areas,
            model_label=label,
        )
        if result.get("status") == "not_started":
            print("Test events:", ", ".join(result["events"]))
            print("LLM estimate:", result["estimate"])
            print("Re-run with --yes to start the one-shot test run.")
        else:
            print(
                _json.dumps(
                    {k: result[k] for k in ("status", "mode", "events", "started_at", "finished_at") if k in result},
                    indent=2,
                    ensure_ascii=False,
                )
            )
    if args.command == "build-grid-features":
        from urban_resilience.grid.features import run_phase3

        for key, item in run_phase3().items():
            print(f"{key}: {item['units']} units, cutoff {item['cutoff']}")
    if args.command == "build-grid-targets":
        from urban_resilience.grid.targets import run_phase2

        for key, summary in run_phase2().items():
            placebo = summary["placebo"]
            print(
                f"{key}: {summary['identifiable_units']}/{summary['units']} units, "
                f"city peak deficit {summary['city_peak_deficit']:.3f}, placebo {placebo.get('status')}"
            )
    if args.command == "build-grid-panel":
        from urban_resilience.grid.build import build_beijing_grid_panels

        report = build_beijing_grid_panels()
        for name, summary in report["panels"].items():
            print(f"{name}: {summary['units']} units, {summary['valid_hours']}/{summary['hours']} valid hours")
        if "od_500m" in report:
            print(f"od_500m: {report['od_500m']['pairs']} pairs, {report['od_500m']['hours']} hours")
    if args.command == "build-terrain":
        from urban_resilience.data.beijing_context_builder import augment_terrain_attributes

        terrain = augment_terrain_attributes()
        for zone_id, values in terrain.items():
            print(
                f"{zone_id}: mean_slope={values['mean_slope_deg']:.2f} deg, steep_ratio={values['steep_terrain_ratio']:.3f}"
            )
    if args.command in ("build-events", "all"):
        from urban_resilience.data.beijing_event_builder import build_beijing_events
        from urban_resilience.data.beijing_warning_event_builder import build_warning_events

        build_beijing_events(args.event_id)
        if not args.event_id:
            build_warning_events()
    if args.command in ("build-controls", "all"):
        from urban_resilience.data.beijing_control_builder import build_non_event_controls

        build_non_event_controls()
    if args.command in ("validate", "all"):
        from urban_resilience.data.beijing_context_builder import validate_beijing_context
        from urban_resilience.data.beijing_research_assets import build_research_asset_inventory

        validate_beijing_context()
        inventory = build_research_asset_inventory()
        print(f"Research asset inventory: {RAW.parent / 'research_asset_inventory.json'}")
        print(inventory["validation"])


if __name__ == "__main__":
    main()
