"""Builds Beijing observed-hindcast event packages from registered weather and mobility."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
from pathlib import Path
from typing import Any, Dict, Iterable, Optional
import urllib.parse
import urllib.request

import numpy as np
import pandas as pd

from prepare_beijing_data import coordinates, read_json, write_json
from urban_resilience.config import ProjectPaths
from urban_resilience.data.beijing_context_builder import ADC_TO_ZONE
from urban_resilience.data.beijing_loader import BeijingMobilityLoader, BeijingSpatialDataLoader

RAW = ProjectPaths.DATA_DIR / "beijing_sources" / "raw"
CONTEXT = ProjectPaths.DATA_DIR / "beijing_context"
EVENTS = ProjectPaths.DATA_DIR / "external"

CORE_OD_EVENT_IDS = {"BJ_20240423_RAIN_HINDCAST", "BJ_20240519_RAIN_HINDCAST", "BJ_20240525_RAIN_HINDCAST"}

# Weather/data-quality rule for core rain events (no model score or mobility outcome involved):
# NOAA airport daily total >= 25 mm OR Open-Meteo/ERA5 district daily maximum >= 25 mm; full window inside OD
# coverage; event day and its 168h-earlier reference not within one day of an official holiday.
# Applied to 2023-09-01..2024-07-07 this admits exactly 2024-04-23, 2024-05-19 and 2024-05-25.
# The 2024-04-08..2024-05-15 registry exclusion (collection artifact) rejects the 04-23 and 05-19 windows,
# so only 2024-05-25 remains usable; ExternalDataLoader enforces this at load time.
CORE_RAIN_SELECTION_RULE = (
    "noaa_airport_daily_ge_25mm_or_era5_district_daily_max_ge_25mm; window_within_od_coverage; "
    "no_holiday_within_1_day_of_event_or_168h_reference"
)

CANDIDATES = [
    {"event_id": "BJ_20240423_RAIN_HINDCAST", "date": "2024-04-23", "hazard_type": "rainstorm", "role": "calibration", "official_source_ids": ["wind_blue_cancellation_20240423"], "model_forecast": "cma_grapes_global"},
    {"event_id": "BJ_20240519_RAIN_HINDCAST", "date": "2024-05-19", "hazard_type": "rainstorm", "role": "calibration", "official_source_ids": ["thunder_blue_20240519", "thunder_blue_cancellation_20240519"], "impact_source_id": "lightning_huairou_20240519", "quantitative_forecast_ids": ["pinggu_rain_blue_20240519"], "model_forecast": "cma_grapes_global", "pre_event_hours": 168, "post_event_hours": 48},
    {
        "event_id": "BJ_20240525_RAIN_HINDCAST",
        "date": "2024-05-25",
        "hazard_type": "rainstorm",
        # Calibration, not test: its city-level mobility drop was inspected before registration.
        "role": "calibration",
        "model_forecast": "cma_grapes_global",
        "pre_event_hours": 168,
        "post_event_hours": 48,
        "selection": {
            "rule": CORE_RAIN_SELECTION_RULE,
            "noaa_airport_daily_precip_mm": 67.0,
            "era5_district_daily_max_mm": 19.1,
            "outcome_inspected_before_registration": True,
            "known_confounders": [
                "saturday_event_day",
                "pre_event_window_contains_BJ_20240519_RAIN_HINDCAST",
                "era5_underestimates_station_rainfall_about_3x",
            ],
        },
    },
    {"event_id": "BJ_20240607_RAIN_HINDCAST", "date": "2024-06-07", "hazard_type": "rainstorm", "role": "test", "model_forecast": "cma_grapes_global"},
    {"event_id": "BJ_20240612_HEAT_HINDCAST", "date": "2024-06-12", "hazard_type": "extreme_heat", "role": "test", "model_forecast": "cma_grapes_global"},
    {"event_id": "BJ_20240618_HEAT_HINDCAST", "date": "2024-06-18", "hazard_type": "extreme_heat", "role": "test", "model_forecast": "cma_grapes_global"},
    {"event_id": "BJ_20240621_RAIN_HINDCAST", "date": "2024-06-21", "hazard_type": "rainstorm", "role": "test", "official_source_ids": ["thunder_blue_20240621"], "quantitative_forecast_ids": ["beijing_rain_range_20240621"], "model_forecast": "cma_grapes_global", "pre_event_hours": 168, "post_event_hours": 48},
    {"event_id": "BJ_20240629_RAIN_HINDCAST", "date": "2024-06-29", "hazard_type": "rainstorm", "role": "test", "model_forecast": "cma_grapes_global"},
]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_within_od_observation_period(value: Any) -> bool:
    return pd.Timestamp(value) <= pd.Timestamp("2024-05-31T23:45:00+08:00")


def download_hourly(candidate: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    features = read_json(RAW / "beijing_districts_datav.geojson")["features"]
    output: Dict[str, Dict[str, Any]] = {}
    for feature in features:
        zone_id = feature["properties"]["adcode"]
        points = list(coordinates(feature["geometry"]))
        lon = sum(point[0] for point in points) / len(points)
        lat = sum(point[1] for point in points) / len(points)
        target = RAW / f"weather_hourly_{candidate['event_id']}_{zone_id}.json"
        end_date = (pd.Timestamp(candidate["date"]) + pd.Timedelta(days=1)).date().isoformat()
        cached = read_json(target).get("hourly", {}) if target.exists() else {}
        if len(cached.get("time", [])) < 48:
            params = urllib.parse.urlencode({
                "latitude": f"{lat:.6f}",
                "longitude": f"{lon:.6f}",
                "start_date": candidate["date"],
                "end_date": end_date,
                "hourly": "temperature_2m,precipitation,rain,wind_speed_10m",
                "timezone": "Asia/Shanghai",
            })
            request = urllib.request.Request(
                f"https://archive-api.open-meteo.com/v1/archive?{params}",
                headers={"User-Agent": "UrbanResilienceResearch/1.0"},
            )
            with urllib.request.urlopen(request, timeout=120) as response:
                target.write_bytes(response.read())
        output[zone_id] = read_json(target)["hourly"]
        if len(output[zone_id].get("time", [])) != 48:
            raise ValueError(f"Incomplete two-day weather series for {candidate['event_id']} / {zone_id}")
    return output


def build_beijing_events(event_ids: Optional[Iterable[str]] = None) -> None:
    """Builds core event packages; ``event_ids`` limits the build so other packages are left untouched."""
    selected = set(event_ids) if event_ids else None
    if selected:
        unknown = selected - {candidate["event_id"] for candidate in CANDIDATES}
        if unknown:
            raise ValueError(f"Unknown event ids: {sorted(unknown)}")
    context = BeijingSpatialDataLoader().load_context()
    loader = BeijingMobilityLoader(context)
    zone_ids = context.zone_ids
    adcode_to_zone = ADC_TO_ZONE
    for candidate in CANDIDATES:
        if selected is not None and candidate["event_id"] not in selected:
            continue
        weather = download_hourly(candidate)
        weather_by_zone = {adcode_to_zone[int(adcode)]: values for adcode, values in weather.items()}
        first_zone = next(iter(weather_by_zone.values()))
        times = pd.to_datetime(first_zone["time"]).tz_localize("Asia/Shanghai")
        if candidate["hazard_type"] == "extreme_heat":
            city_series = np.max(np.array([values["temperature_2m"] for values in weather_by_zone.values()]), axis=0)
            peak_index = int(np.argmax(city_series[:24]))
            peak_intensity = float(np.clip(city_series[peak_index] / 40.0, 0.0, 1.0))
            zone_intensity = {
                zone_id: float(np.clip(np.max(values["temperature_2m"][:24]) / 40.0, 0.0, 1.0))
                for zone_id, values in weather_by_zone.items()
            }
        else:
            city_series = np.mean(np.array([values["precipitation"] for values in weather_by_zone.values()]), axis=0)
            peak_index = int(np.argmax(city_series[:24]))
            peak_intensity = float(np.clip(city_series[peak_index] / 20.0, 0.0, 1.0))
            zone_intensity = {
                zone_id: float(np.clip(np.max(values["precipitation"][:24]) / 20.0, 0.0, 1.0))
                for zone_id, values in weather_by_zone.items()
            }
        peak_time = times[peak_index]
        event_id = candidate["event_id"]
        if event_id not in CORE_OD_EVENT_IDS:
            print(f"Skip {event_id}: outside the core OD-covered event set; retain as diagnostic only")
            continue
        pre_event_hours = int(candidate.get("pre_event_hours", 48))
        post_event_hours = int(candidate.get("post_event_hours", 48))
        start = peak_time - pd.Timedelta(hours=pre_event_hours)
        total_hours = pre_event_hours + 18 + post_event_hours
        loader.spatial_loader.validate_od_analysis_window(start, total_hours)
        hourly, observed_od, timestamps = loader.load_observed_window(start, total_hours, require_od=True)
        event_dir = EVENTS / candidate["event_id"]
        event_dir.mkdir(parents=True, exist_ok=True)

        activity_rows = []
        for hour, timestamp in enumerate(timestamps):
            for zone_id in zone_ids:
                activity_rows.append({
                    "timestamp": timestamp.isoformat(),
                    "zone_id": zone_id,
                    "activity_metric": hourly.iloc[hour][zone_id],
                    "metric_type": "gaode_inflow",
                })
        activity_path = event_dir / "activity.csv"
        pd.DataFrame(activity_rows).to_csv(activity_path, index=False)
        od_path = None
        if observed_od:
            od_rows = []
            for hour, matrix in observed_od.items():
                for origin in zone_ids:
                    for destination in zone_ids:
                        od_rows.append({
                            "hour": hour,
                            "origin_zone_id": origin,
                            "destination_zone_id": destination,
                            "flow": matrix.loc[origin, destination],
                        })
            od_path = event_dir / "od.csv"
            pd.DataFrame(od_rows).to_csv(od_path, index=False)

        weights_path = CONTEXT / "grid_to_district_weights.csv"
        weights = pd.read_csv(weights_path)
        weights.to_csv(event_dir / "zones.csv", index=False)
        weather_rows = []
        for zone_id, values in weather_by_zone.items():
            for index, timestamp in enumerate(times):
                weather_rows.append({
                    "timestamp": timestamp.isoformat(),
                    "zone_id": zone_id,
                    "temperature_2m": values["temperature_2m"][index],
                    "precipitation": values["precipitation"][index],
                    "rain": values["rain"][index],
                    "wind_speed_10m": values["wind_speed_10m"][index],
                })
        weather_path = event_dir / "weather.csv"
        pd.DataFrame(weather_rows).to_csv(weather_path, index=False)
        from urban_resilience.data.noaa_hourly import load_noaa_hourly

        event_date = pd.Timestamp(candidate["date"]).tz_localize("Asia/Shanghai")
        station_weather = load_noaa_hourly(event_date, event_date + pd.Timedelta(days=1))
        if station_weather.empty:
            raise ValueError(f"NOAA station observations are empty for {candidate['event_id']}")
        station_weather_path = event_dir / "station_weather.csv"
        station_weather.to_csv(station_weather_path, index=False)
        model_forecast_path = None
        model_forecast_checksums: Dict[str, str] = {}
        if candidate.get("model_forecast") == "cma_grapes_global":
            from urban_resilience.data.model_forecast import build_cma_grapes_event_forecast

            model_forecast_path, model_forecast_checksums = build_cma_grapes_event_forecast(candidate, event_dir)
        impact_source = None
        impact_path = None
        if candidate.get("impact_source_id"):
            impact_source = read_json(ProjectPaths.DATA_DIR / "beijing_sources" / "impact_sources.json")[
                candidate["impact_source_id"]
            ]
            impact_path = event_dir / "impacts.csv"
            pd.DataFrame([{
                "zone_id": impact_source["zone_id"],
                "impact_score": impact_source["injured_count"],
                "impact_type": impact_source["impact_type"],
            }]).to_csv(impact_path, index=False)

        summary_registry_path = ProjectPaths.DATA_DIR / "beijing_sources" / "event_rainfall_summaries.json"
        rainfall_summary = None
        rainfall_summary_path = None
        if summary_registry_path.is_file():
            rainfall_summary = read_json(summary_registry_path).get(candidate["event_id"])
        if rainfall_summary:
            rainfall_summary_path = event_dir / "rainfall_summary.json"
            write_json(rainfall_summary_path, rainfall_summary)

        retrieved_at = datetime.now(timezone.utc).isoformat()
        event = {
            "event_id": candidate["event_id"],
            "city_name": "Beijing",
            "hazard_type": candidate["hazard_type"],
            "start_time": peak_time.isoformat(),
            "end_time": (peak_time + pd.Timedelta(hours=18)).isoformat(),
            "forecast_available_time": retrieved_at,
            "lead_time_hours": 12,
            "duration_hours": 18,
            "total_hours": total_hours,
            "event_start_hour": pre_event_hours,
            "peak_intensity": peak_intensity,
            "hazard_intensity_source": (
                "derived_from_open_meteo_temperature_celsius_divided_by_40_clipped"
                if candidate["hazard_type"] == "extreme_heat"
                else "derived_from_open_meteo_hourly_precipitation_mm_divided_by_20_clipped"
            ),
            "hazard_distribution": zone_intensity,
            "hazard_forecast_source": "Open-Meteo Historical / ERA5 reanalysis (observed hindcast)",
            "hazard_forecast_available_time": retrieved_at,
            "forecast_source": "Open-Meteo Historical / ERA5 reanalysis",
            "role": candidate["role"],
            "data_kind": "observed",
            "provenance_status": loader.registry["provenance_status"],
            "input_mode": "observed_hindcast",
            "validation_scope": "od_mobility_hindcast",
            "require_observed_od": True,
            "component_provenance": {
                "mobility": {"data_kind": "observed", "status": loader.registry["provenance_status"]},
                "od": {
                    "data_kind": "observed",
                    "status": loader.registry["provenance_status"],
                    "full_analysis_window": True,
                    "post_event_use": "evaluation_only",
                },
                "weather": {"data_kind": "observed", "mode": "observed_hindcast"},
                "physical_impacts": {
                    "status": "partial_single_district" if impact_source else "unavailable",
                    "participates_in_prediction": False,
                },
                "static_context": {"status": "current_coverage_limited"},
            },
        }
        if model_forecast_path:
            event["numerical_forecast"] = {
                "model": "cma_grapes_global",
                "source": "Open-Meteo Historical Forecast API",
                "documentation_url": "https://open-meteo.com/en/docs/historical-forecast-api",
                "data_kind": "historical_operational_model_forecast",
                "initialization_metadata": "exact_run_not_exposed_by_api",
                "file": "model_forecast_weather.csv",
            }
        official_registry = read_json(ProjectPaths.DATA_DIR / "beijing_sources" / "official_sources.json")
        official_sources = [
            official_registry[source_id]
            for source_id in candidate.get("official_source_ids", [])
        ]
        if official_sources:
            event["official_notices"] = [
                {
                    key: source[key]
                    for key in ("title", "url", "published_at", "source_role")
                }
                for source in official_sources
            ]
        forecast_registry_path = ProjectPaths.DATA_DIR / "beijing_sources" / "quantitative_forecasts.json"
        quantitative_forecasts = []
        if forecast_registry_path.is_file():
            forecast_registry = read_json(forecast_registry_path)
            quantitative_forecasts = [
                forecast_registry[source_id]
                for source_id in candidate.get("quantitative_forecast_ids", [])
            ]
        if quantitative_forecasts:
            event["quantitative_forecasts"] = quantitative_forecasts
        if candidate.get("selection"):
            event["selection"] = candidate["selection"]
        write_json(event_dir / "event.json", event)
        noaa_registry = read_json(ProjectPaths.DATA_DIR / "beijing_sources" / "noaa_hourly.json")
        write_json(event_dir / "quality.json", {
            "active_grid_gate": "hourly mean >=80%, each 15-minute timestep >=50%, no zero rows or imputation",
            "station_observations": "noaa_54511099999_single_airport_station_not_district_complete",
            "event_rainfall_summary": (
                rainfall_summary["provenance_status"]
                if rainfall_summary
                else "unavailable"
            ),
            "spatial_mapping": "district_boundary_area_intersection_with_approximate_500m_squares",
            "selection_bias": loader.registry["selection_bias"],
            "od_status": f"observed_{Path(loader.registry['files']['od']['path']).stem}_full_analysis_window",
            "full_analysis_window_within_od_coverage": True,
            "gravity_od_fallback": False,
            "post_event_od_use": "evaluation_only",
            "physical_impacts_status": impact_source["source_level"] if impact_source else "authorization_required",
            "impact_coverage": impact_source["coverage"] if impact_source else "unavailable",
            "official_forecast_status": (
                "quantitative_warning_registered_not_grid_forecast"
                if quantitative_forecasts
                else "authorization_required"
            ),
            "model_forecast_status": (
                "cma_grapes_series_registered_exact_initialization_unavailable"
                if model_forecast_path
                else "unavailable"
            ),
            "mobility_provenance_status": loader.registry["provenance_status"],
            "known_confounders": candidate.get("selection", {}).get("known_confounders", []),
        })
        provenance = {
            "event_id": candidate["event_id"],
            "data_kind": "observed",
            "provenance_status": loader.registry["provenance_status"],
            "is_verified_observed": loader.registry["provenance_status"] == "verified",
            "source_name": "Internal Gaode aggregates + Open-Meteo Historical/ERA5 + NOAA ISD airport station",
            "source_url": "https://archive-api.open-meteo.com/v1/archive",
            "dataset_id": loader.registry["dataset_id"],
            "license": loader.registry["license"] + "; Open-Meteo CC BY 4.0; NOAA public data",
            "retrieved_at": retrieved_at,
            "aggregation_method": loader.registry["aggregation_method"] + "; hourly Open-Meteo district point series; NOAA single-station UTC hourly observations",
            "raw_file_checksums": {
                "inflow.h5": loader.registry["files"]["inflow"]["sha256"],
                "od.h5": loader.registry["files"]["od"]["sha256"],
                "noaa_54511099999_2024.csv": noaa_registry["raw_file_sha256"],
            },
            "checksums": {
                "event.json": sha256(event_dir / "event.json"),
                "zones.csv": sha256(event_dir / "zones.csv"),
                "activity.csv": sha256(activity_path),
                "weather.csv": sha256(weather_path),
                "station_weather.csv": sha256(station_weather_path),
            },
        }
        for source in official_sources:
            provenance["raw_file_checksums"][Path(source["local_file"]).name] = source["sha256"]
        for forecast in quantitative_forecasts:
            provenance["raw_file_checksums"][Path(forecast["local_file"]).name] = forecast["sha256"]
        if impact_source and impact_path:
            provenance["raw_file_checksums"][Path(impact_source["local_file"]).name] = impact_source["sha256"]
            for corroboration in impact_source.get("corroborating_sources", []):
                provenance["raw_file_checksums"][Path(corroboration["local_file"]).name] = corroboration["sha256"]
            provenance["checksums"]["impacts.csv"] = sha256(impact_path)
        if rainfall_summary and rainfall_summary_path:
            provenance["raw_file_checksums"][Path(rainfall_summary["local_file"]).name] = rainfall_summary["sha256"]
            provenance["checksums"]["rainfall_summary.json"] = sha256(rainfall_summary_path)
        if model_forecast_path:
            provenance["raw_file_checksums"].update(model_forecast_checksums)
            provenance["checksums"]["model_forecast_weather.csv"] = sha256(model_forecast_path)
        if od_path:
            provenance["checksums"]["od.csv"] = sha256(od_path)
        write_json(event_dir / "PROVENANCE.json", provenance)
        print(f"Built {candidate['event_id']} at {peak_time} ({candidate['hazard_type']})")
