"""Builds full-OD Beijing non-event reference windows from existing mobility and public weather."""

from __future__ import annotations

import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

import pandas as pd

from prepare_beijing_data import write_json
from urban_resilience.config import ProjectPaths
from urban_resilience.data.beijing_event_builder import download_hourly
from urban_resilience.data.beijing_loader import BeijingMobilityLoader, BeijingSpatialDataLoader
from urban_resilience.data.beijing_research_assets import load_holiday_overlaps


CONTROLS = [
    {"event_id": "BJ_20240410_NON_EVENT_CONTROL", "date": "2024-04-10"},
    {"event_id": "BJ_20240508_NON_EVENT_CONTROL", "date": "2024-05-08"},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_control(candidate: Dict[str, str]) -> Path:
    context = BeijingSpatialDataLoader().load_context()
    loader = BeijingMobilityLoader(context)
    event_id = candidate["event_id"]
    start_time = pd.Timestamp(candidate["date"] + "T09:00:00+08:00")
    pre_hours = 48
    duration = 18
    post_hours = 48
    total_hours = pre_hours + duration + post_hours
    start = start_time - pd.Timedelta(hours=pre_hours)
    loader.spatial_loader.validate_od_analysis_window(start, total_hours)
    hourly, observed_od, timestamps = loader.load_observed_window(start, total_hours, require_od=True)

    weather = download_hourly(candidate)
    weather_rows = []
    adcode_weather = list(weather.values())
    if not adcode_weather:
        raise ValueError(f"No weather returned for {event_id}")
    city_precipitation = pd.DataFrame([
        values["precipitation"] for values in adcode_weather
    ]).mean(axis=0).to_numpy()

    from urban_resilience.data.beijing_context_builder import ADC_TO_ZONE

    for adcode, values in weather.items():
        zone_id = ADC_TO_ZONE[int(adcode)]
        times = pd.to_datetime(values["time"]).tz_localize("Asia/Shanghai")
        for index, timestamp in enumerate(times):
            weather_rows.append({
                "timestamp": timestamp.isoformat(),
                "zone_id": zone_id,
                "temperature_2m": values["temperature_2m"][index],
                "precipitation": values["precipitation"][index],
                "rain": values["rain"][index],
                "wind_speed_10m": values["wind_speed_10m"][index],
            })

    event_dir = ProjectPaths.DATA_DIR / "external" / event_id
    event_dir.mkdir(parents=True, exist_ok=True)
    activity_rows = []
    for hour, timestamp in enumerate(timestamps):
        for zone_id in context.zone_ids:
            activity_rows.append({
                "timestamp": timestamp.isoformat(),
                "zone_id": zone_id,
                "activity_metric": hourly.iloc[hour][zone_id],
                "metric_type": "gaode_inflow",
            })
    activity_path = event_dir / "activity.csv"
    pd.DataFrame(activity_rows).to_csv(activity_path, index=False)
    od_rows = []
    for hour, matrix in observed_od.items():
        for origin in context.zone_ids:
            for destination in context.zone_ids:
                od_rows.append({
                    "hour": hour,
                    "origin_zone_id": origin,
                    "destination_zone_id": destination,
                    "flow": matrix.loc[origin, destination],
                })
    od_path = event_dir / "od.csv"
    pd.DataFrame(od_rows).to_csv(od_path, index=False)
    weights_path = ProjectPaths.DATA_DIR / "beijing_context" / "grid_to_district_weights.csv"
    zones_path = event_dir / "zones.csv"
    pd.read_csv(weights_path).to_csv(zones_path, index=False)
    weather_path = event_dir / "weather.csv"
    pd.DataFrame(weather_rows).to_csv(weather_path, index=False)

    retrieved_at = datetime.now(timezone.utc).isoformat()
    holidays = load_holiday_overlaps(start, start + pd.Timedelta(hours=total_hours))
    event = {
        "event_id": event_id,
        "city_name": "Beijing",
        "hazard_type": "rainstorm",
        "start_time": start_time.isoformat(),
        "end_time": (start_time + pd.Timedelta(hours=duration)).isoformat(),
        "forecast_available_time": start.isoformat(),
        "lead_time_hours": 12,
        "baseline_window_hours": 24,
        "duration_hours": duration,
        "total_hours": total_hours,
        "event_start_hour": pre_hours,
        "peak_intensity": 0.0,
        "hazard_distribution": None,
        "hazard_forecast_source": "Open-Meteo historical weather for non-event reference",
        "hazard_forecast_available_time": retrieved_at,
        "forecast_source": "Non-event reference; no disaster warning input",
        "role": "calibration",
        "data_kind": "observed",
        "provenance_status": "verified",
        "input_mode": "observed_hindcast",
        "validation_scope": "non_event_control",
        "require_observed_od": True,
        "component_provenance": {
            "mobility": {"data_kind": "observed", "status": "verified"},
            "od": {
                "data_kind": "observed",
                "status": "verified",
                "full_analysis_window": True,
                "post_event_use": "evaluation_only",
            },
            "weather": {"data_kind": "observed", "mode": "observed_hindcast"},
            "physical_impacts": {"status": "not_applicable_non_event_reference"},
        },
        "control_semantics": {
            "description": "Ordinary reference window without a registered disaster warning; not a zero-impact observation.",
            "city_mean_precipitation_mm_48h": float(city_precipitation.sum()),
            "holiday_overlaps": holidays,
        },
    }
    event_path = event_dir / "event.json"
    write_json(event_path, event)
    write_json(event_dir / "quality.json", {
        "control_type": "non_event_reference",
        "full_analysis_window_within_od_coverage": True,
        "gravity_od_fallback": False,
        "city_mean_precipitation_mm_48h": float(city_precipitation.sum()),
        "holiday_overlaps": holidays,
        "physical_impacts_status": "not_applicable_non_event_reference",
    })
    raw_weather = ProjectPaths.DATA_DIR / "beijing_sources" / "raw"
    raw_checksums = {
        f"weather_hourly_{event_id}_{adcode}.json": sha256(raw_weather / f"weather_hourly_{event_id}_{adcode}.json")
        for adcode in weather
    }
    raw_checksums["inflow.h5"] = loader.registry["files"]["inflow"]["sha256"]
    raw_checksums["od.h5"] = loader.registry["files"]["od"]["sha256"]
    provenance = {
        "event_id": event_id,
        "data_kind": "observed",
        "provenance_status": "verified",
        "is_verified_observed": True,
        "source_name": "Internal Gaode aggregates + Open-Meteo historical weather",
        "source_url": "https://archive-api.open-meteo.com/v1/archive",
        "dataset_id": loader.registry["dataset_id"],
        "license": loader.registry["license"] + "; Open-Meteo CC BY 4.0",
        "retrieved_at": retrieved_at,
        "aggregation_method": loader.registry["aggregation_method"],
        "raw_file_checksums": raw_checksums,
        "checksums": {
            "event.json": sha256(event_path),
            "zones.csv": sha256(zones_path),
            "activity.csv": sha256(activity_path),
            "od.csv": sha256(od_path),
            "weather.csv": sha256(weather_path),
        },
    }
    write_json(event_dir / "PROVENANCE.json", provenance)
    return event_dir


def build_non_event_controls() -> None:
    for candidate in CONTROLS:
        path = build_control(candidate)
        print(f"Built non-event reference: {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--event-id", choices=[item["event_id"] for item in CONTROLS])
    args = parser.parse_args()
    if args.event_id:
        build_control(next(item for item in CONTROLS if item["event_id"] == args.event_id))
    else:
        build_non_event_controls()


if __name__ == "__main__":
    main()
