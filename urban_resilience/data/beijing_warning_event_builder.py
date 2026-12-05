"""Builds ex-ante Beijing heat events from official government warnings."""

from __future__ import annotations

from datetime import datetime, timezone
import pandas as pd

from prepare_beijing_data import write_json
from urban_resilience.config import ProjectPaths
from urban_resilience.data.beijing_event_builder import is_within_od_observation_period, sha256
from urban_resilience.data.beijing_loader import BeijingMobilityLoader, BeijingSpatialDataLoader

WARNINGS = [
    {
        "event_id": "BJ_20240611_HEAT_EX_ANTE",
        "start_time": "2024-06-11T13:00:00+08:00",
        "forecast_available_time": "2024-06-10T17:00:00+08:00",
        "source_url": "https://yjglj.beijing.gov.cn/art/2024/6/10/art_2472_676806.html",
        "source_file": "heat_orange_20240610.html",
        "source_name": "Beijing Emergency Management / Beijing Meteorological Bureau",
    },
    {
        "event_id": "BJ_20240617_HEAT_EX_ANTE",
        "start_time": "2024-06-17T13:00:00+08:00",
        "forecast_available_time": "2024-06-16T17:00:00+08:00",
        "source_url": "https://www.beijing.gov.cn/fuwu/bmfw/sy/jrts/tzxx/202406/t20240616_3713672.html",
        "source_file": "heat_orange_20240616.html",
        "source_name": "Beijing Municipal Government / Beijing Meteorological Bureau",
    },
]


def build_warning_events() -> None:
    context = BeijingSpatialDataLoader().load_context()
    loader = BeijingMobilityLoader(context)
    for warning in WARNINGS:
        peak_time = pd.Timestamp(warning["start_time"])
        if not is_within_od_observation_period(peak_time):
            print(f"Skip {warning['event_id']}: outside the OD observation period; diagnostic only")
            continue
        start = peak_time - pd.Timedelta(hours=48)
        total_hours = 120
        hourly, _, timestamps = loader.load_observed_window(start, total_hours, require_od=False)
        event_dir = ProjectPaths.DATA_DIR / "external" / warning["event_id"]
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

        weights_path = ProjectPaths.DATA_DIR / "beijing_context" / "grid_to_district_weights.csv"
        weights = pd.read_csv(weights_path)
        weights.to_csv(event_dir / "zones.csv", index=False)
        event = {
            "event_id": warning["event_id"],
            "city_name": "Beijing",
            "hazard_type": "extreme_heat",
            "start_time": warning["start_time"],
            "end_time": (peak_time + pd.Timedelta(hours=6)).isoformat(),
            "forecast_available_time": warning["forecast_available_time"],
            "lead_time_hours": 20,
            "duration_hours": 6,
            "total_hours": total_hours,
            "event_start_hour": 48,
            "peak_intensity": 0.925,
            "hazard_intensity_source": "explicit_synthetic_warning_scenario_not_official_measurement",
            "hazard_distribution": None,
            "hazard_forecast_source": warning["source_name"],
            "hazard_forecast_available_time": warning["forecast_available_time"],
            "forecast_source": warning["source_name"],
            "role": "test",
            "data_kind": "observed",
            "provenance_status": "unverified",
            "input_mode": "ex_ante_forecast",
            "validation_scope": "ex_ante_scenario",
            "require_observed_od": False,
            "component_provenance": {
                "mobility": {"data_kind": "observed", "status": "unverified_for_this_package"},
                "od": {"status": "unavailable", "gravity_fallback_allowed_in_core": False},
                "weather": {"data_kind": "observed", "mode": "ex_ante_official_warning"},
                "hazard_intensity": {"status": "synthetic_warning_scenario"},
                "physical_impacts": {"status": "unavailable"},
            },
        }
        write_json(event_dir / "event.json", event)
        write_json(event_dir / "quality.json", {
            "forecast_source_verified": True,
            "forecast_available_time": warning["forecast_available_time"],
            "forecast_url": warning["source_url"],
            "mobility_provenance_status": "unverified",
            "hazard_distribution": None,
            "hazard_intensity_source": "explicit_synthetic_warning_scenario_not_official_measurement",
            "note": "Official warning timestamp and text are used; peak intensity is an explicit synthetic scenario parameter, not an official observation; no post-event weather is used as ex-ante forcing.",
        })
        retrieved_at = datetime.now(timezone.utc).isoformat()
        provenance = {
            "event_id": warning["event_id"],
            "data_kind": "observed",
            "provenance_status": "unverified",
            "is_verified_observed": False,
            "source_name": warning["source_name"],
            "source_url": warning["source_url"],
            "dataset_id": loader.registry["dataset_id"],
            "license": loader.registry["license"] + "; official government public notice",
            "retrieved_at": retrieved_at,
            "aggregation_method": loader.registry["aggregation_method"] + "; official warning time window, no post-event ex-ante intensity inference",
            "raw_file_checksums": {
                "inflow.h5": loader.registry["files"]["inflow"]["sha256"],
                "od.h5": loader.registry["files"]["od"]["sha256"],
                warning["source_file"]: sha256(ProjectPaths.DATA_DIR / "beijing_sources" / "raw" / "official" / warning["source_file"]),
            },
            "checksums": {
                "event.json": sha256(event_dir / "event.json"),
                "zones.csv": sha256(event_dir / "zones.csv"),
                "activity.csv": sha256(activity_path),
            },
        }
        write_json(event_dir / "PROVENANCE.json", provenance)
        print(f"Built {warning['event_id']} from {warning['source_url']}")


if __name__ == "__main__":
    build_warning_events()
