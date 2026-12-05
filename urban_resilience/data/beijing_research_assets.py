"""Unified access to Beijing's registered auxiliary research assets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths


RISK_ZONE_PREFIXES = {
    "01门头沟区": "BJ_MENTOUGOU",
    "02房山区": "BJ_FANGSHAN",
    "03通州区": "BJ_TONGZHOU",
    "04顺义区": "BJ_SHUNYI",
    "05大兴区": "BJ_DAXING",
    "06昌平区": "BJ_CHANGPING",
    "07平谷区": "BJ_PINGGU",
    "08怀柔区": "BJ_HUAIROU",
    "09密云区": "BJ_MIYUN",
    "10延庆区": "BJ_YANQING",
}


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _clean_record(record: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = {}
    for key, value in record.items():
        if isinstance(value, (np.integer, np.floating)):
            value = value.item()
        if isinstance(value, float) and not np.isfinite(value):
            value = None
        cleaned[key] = value
    return cleaned


def load_static_research_assets(source_dir: Optional[Path] = None) -> Dict[str, Any]:
    root = Path(source_dir) if source_dir else ProjectPaths.DATA_DIR / "beijing_sources"
    rainwater_path = root / "water_yearbook_2024_district_rainwater.csv"
    rainwater = {}
    if rainwater_path.is_file():
        frame = pd.read_csv(rainwater_path)
        rainwater = {
            row.zone_id: {
                "facility_count_2024": int(row.facility_count),
                "capacity_10k_m3_2024": float(row.capacity_10k_m3),
                "utilization_10k_m3_2024": float(row.utilization_10k_m3),
                "source_table": str(row.source_table),
                "printed_page": int(row.printed_page),
                "interpretation": "rainwater_utilization_not_drainage_capacity",
            }
            for row in frame.itertuples()
        }

    risk_path = root / "flood_risk_maps.json"
    risk: Dict[str, Dict[str, Any]] = {}
    if risk_path.is_file():
        registry = _read_json(risk_path)
        for item in registry.get("extracted_tifs", []):
            relative = Path(item["path"])
            zone_id = next(
                (zone for prefix, zone in RISK_ZONE_PREFIXES.items() if prefix in relative.parts),
                None,
            )
            if zone_id is None:
                continue
            record = risk.setdefault(zone_id, {
                "available": True,
                "map_types": [],
                "files": [],
                "interpretation": "historical_risk_background_not_event_impact_or_drainage_capacity",
            })
            name = relative.name
            map_type = (
                "historical_waterlogging_points" if "典型历史" in name
                else "underpasses" if "下凹" in name
                else "waterlogging_risk_distribution"
            )
            if map_type not in record["map_types"]:
                record["map_types"].append(map_type)
            if (root / relative).is_file():
                record["files"].append({
                    "path": str(relative),
                    "sha256": item["sha256"],
                })
    agentic_path = root / "agentic_scenario_registry.json"
    agentic_scenarios = _read_json(agentic_path).get("scenarios", []) if agentic_path.is_file() else []
    return {
        "rainwater_utilization": rainwater,
        "flood_risk_background": risk,
        "agentic_scenarios": agentic_scenarios,
        "sources": {
            "rainwater": "water_yearbook_2024_district_rainwater.csv",
            "flood_risk": "flood_risk_maps.json",
            "agentic_scenarios": "agentic_scenario_registry.json",
        },
    }


def load_event_evidence(event_id: str, source_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    root = Path(source_dir) if source_dir else ProjectPaths.DATA_DIR / "beijing_sources"
    records: List[Dict[str, Any]] = []
    news_registry_path = root / "reliable_news_event_records.json"
    if news_registry_path.is_file():
        registry = _read_json(news_registry_path)
        if event_id in registry.get("events", []):
            news_path = root / registry["records_file"]
            frame = pd.read_csv(news_path)
            for row in frame[frame["event_id"] == event_id].to_dict("records"):
                records.append({
                    **_clean_record(row),
                    "record_origin": "reliable_news_structured_event_evidence",
                    "registry_sha256": registry["sha256"],
                })
    impact_path = root / "impact_sources.json"
    if impact_path.is_file():
        for record in _read_json(impact_path).values():
            if record.get("event_id") == event_id:
                records.append({
                    **_clean_record(record),
                    "record_origin": "media_corroborated_incident_registry",
                })
    return records


def load_quantitative_forecasts(event_id: str, source_dir: Optional[Path] = None) -> List[Dict[str, Any]]:
    root = Path(source_dir) if source_dir else ProjectPaths.DATA_DIR / "beijing_sources"
    path = root / "quantitative_forecasts.json"
    if not path.is_file():
        return []
    return [
        _clean_record(record)
        for record in _read_json(path).values()
        if record.get("event_id") == event_id
    ]


def load_holiday_overlaps(
    start: Any,
    end: Any,
    source_dir: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    root = Path(source_dir) if source_dir else ProjectPaths.DATA_DIR / "beijing_sources"
    path = root / "holiday_calendar.json"
    if not path.is_file():
        return []
    start_time = pd.Timestamp(start)
    end_time = pd.Timestamp(end)
    overlaps = []
    for period in _read_json(path).get("periods", []):
        period_start = pd.Timestamp(period["start"]).tz_localize("Asia/Shanghai")
        period_end = pd.Timestamp(period["end"]).tz_localize("Asia/Shanghai") + pd.Timedelta(days=1)
        if start_time < period_end and end_time > period_start:
            overlaps.append(dict(period))
    return overlaps


def load_event_research_assets(
    event_id: str,
    start_time: Any,
    total_hours: int,
    event_start_hour: int,
    source_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    window_start = pd.Timestamp(start_time) - pd.Timedelta(hours=event_start_hour)
    window_end = pd.Timestamp(start_time) + pd.Timedelta(hours=total_hours - event_start_hour)
    evidence = load_event_evidence(event_id, source_dir=source_dir)
    forecasts = load_quantitative_forecasts(event_id, source_dir=source_dir)
    holidays = load_holiday_overlaps(window_start, window_end, source_dir=source_dir)
    return {
        "event_id": event_id,
        "event_evidence": evidence,
        "quantitative_forecasts": forecasts,
        "holiday_overlaps": holidays,
        "summary": {
            "event_evidence_count": len(evidence),
            "quantitative_forecast_count": len(forecasts),
            "holiday_overlap_count": len(holidays),
        },
        "usage": {
            "post_event_records": "evaluation_and_qualitative_review_only",
            "physical_impacts": "not_citywide_complete_unless_explicitly_registered",
        },
    }


def validate_research_assets() -> Dict[str, Any]:
    """Validates registered auxiliary files and available Beijing event packages."""
    root = ProjectPaths.DATA_DIR / "beijing_sources"
    static = load_static_research_assets(root)
    if len(static["rainwater_utilization"]) != 16:
        raise ValueError("Expected official rainwater-utilization records for all 16 Beijing districts.")

    risk = _read_json(root / "flood_risk_maps.json")
    risk_files = [
        root / Path(item["path"])
        for item in risk.get("raw_attachments", []) + risk.get("extracted_tifs", [])
    ]
    missing_risk = [str(path) for path in risk_files if not path.is_file()]
    if missing_risk:
        raise FileNotFoundError(f"Missing registered flood-risk files: {missing_risk}")

    historical_zones = {}
    for registry_path in sorted((root / "raw").glob("historical_osm_*.json")):
        registry = _read_json(registry_path)
        if not registry.get("event_id"):
            continue
        paths = [
            root / "raw" / Path(record["file"])
            for group in ("roads", "pois")
            for record in registry.get(group, {}).values()
        ]
        missing = [str(path) for path in paths if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Missing historical OSM files in {registry_path}: {missing}")
        historical_zones[registry["event_id"]] = len(paths) // 2

    from urban_resilience.data.external_loader import ExternalDataLoader, QualityExcludedEventError

    event_counts = {}
    for event_dir in sorted((ProjectPaths.DATA_DIR / "external").glob("BJ_*")):
        if not (event_dir / "event.json").is_file():
            continue
        metadata = _read_json(event_dir / "event.json")
        scope = metadata.get("validation_scope", "diagnostic")
        if scope not in ("od_mobility_hindcast", "non_event_control"):
            continue
        try:
            dataset = ExternalDataLoader().load_event(event_dir, verify_checksums=True)
        except QualityExcludedEventError as exc:
            event_counts[metadata["event_id"]] = {"scope": scope, "status": "quality_excluded", "reason": str(exc)}
            continue
        event_counts[metadata["event_id"]] = {
            "scope": scope,
            "status": "usable",
            "zones": len(dataset.target_zones),
            "hours": len(dataset.hourly_zone_activity),
            "hazard_complete": dataset.hazard_coverage_complete,
        }
    return {
        "rainwater_districts": len(static["rainwater_utilization"]),
        "flood_risk_background_districts": len(static["flood_risk_background"]),
        "flood_risk_files": len(risk_files),
        "historical_event_zone_layers": historical_zones,
        "validated_events": event_counts,
    }


def build_research_asset_inventory(output_path: Optional[Path] = None) -> Dict[str, Any]:
    """Builds a machine-readable inventory of registered and actively used Beijing assets."""
    from datetime import datetime, timezone

    validation = validate_research_assets()
    static = load_static_research_assets()
    mobility_registry = _read_json(ProjectPaths.DATA_DIR / "AI_Resilience" / "beijing_registry.json")
    events = []
    for event_dir in sorted((ProjectPaths.DATA_DIR / "external").glob("BJ_*")):
        event_path = event_dir / "event.json"
        if not event_path.is_file():
            continue
        metadata = _read_json(event_path)
        activity = pd.read_csv(event_dir / "activity.csv")
        activity_hours = sorted(int(value) for value in activity.groupby("zone_id").size().unique())
        weather_path = event_dir / "weather.csv"
        weather_hours = None
        if weather_path.is_file():
            weather = pd.read_csv(weather_path)
            weather_hours = sorted(int(value) for value in weather.groupby("zone_id").size().unique())
        expected_files = [
            "event.json", "PROVENANCE.json", "quality.json", "zones.csv", "activity.csv",
            "weather.csv", "station_weather.csv", "model_forecast_weather.csv", "od.csv", "impacts.csv",
        ]
        events.append({
            "event_id": metadata["event_id"],
            "validation_scope": metadata.get("validation_scope", "diagnostic"),
            "role": metadata["role"],
            "input_mode": metadata["input_mode"],
            "activity_zones": int(activity["zone_id"].nunique()),
            "activity_hours_per_zone": activity_hours,
            "weather_hours_per_zone": weather_hours,
            "files": {name: (event_dir / name).is_file() for name in expected_files},
            "component_provenance": metadata.get("component_provenance", {}),
            "quality_path": str(event_dir / "quality.json"),
            "provenance_path": str(event_dir / "PROVENANCE.json"),
        })

    historical = []
    for registry_path in sorted((ProjectPaths.DATA_DIR / "beijing_sources" / "raw").glob("historical_osm_*.json")):
        registry = _read_json(registry_path)
        if not registry.get("event_id"):
            continue
        historical.append({
            "event_id": registry["event_id"],
            "query_date": registry["query_date"],
            "registry": str(registry_path),
            "road_status": registry.get("road_status"),
            "poi_status": registry.get("poi_status"),
            "road_districts": len(registry.get("roads", {})),
            "poi_districts": len(registry.get("pois", {})),
        })

    news_registry = _read_json(ProjectPaths.DATA_DIR / "beijing_sources" / "reliable_news_event_records.json")
    news = pd.read_csv(ProjectPaths.DATA_DIR / "beijing_sources" / news_registry["records_file"])
    payload = {
        "schema_version": "1.0.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "city": "Beijing",
        "mobility": {
            "dataset_id": mobility_registry["dataset_id"],
            "registry": str(ProjectPaths.DATA_DIR / "AI_Resilience" / "beijing_registry.json"),
            "provenance_status": mobility_registry["provenance_status"],
            "activity_unit": mobility_registry["activity_unit"],
            "timestamp_timezone": mobility_registry["timestamp_timezone"],
            "coordinate_reference": mobility_registry["coordinate_reference"],
            "active_sources": mobility_registry["files"],
            "selection_bias": mobility_registry["selection_bias"],
        },
        "static_context": {
            "district_attributes": str(ProjectPaths.DATA_DIR / "beijing_context" / "district_attributes.json"),
            "grid_to_district_weights": str(ProjectPaths.DATA_DIR / "beijing_context" / "grid_to_district_weights.csv"),
            "source_manifest": str(ProjectPaths.DATA_DIR / "beijing_sources" / "source_manifest.json"),
            "rainwater_districts": len(static["rainwater_utilization"]),
            "flood_risk_background_districts": len(static["flood_risk_background"]),
            "agentic_scenario_count": len(static["agentic_scenarios"]),
        },
        "historical_osm": historical,
        "events": events,
        "auxiliary_sources": {
            "reliable_news_records": len(news),
            "reliable_news_registry": str(ProjectPaths.DATA_DIR / "beijing_sources" / "reliable_news_event_records.json"),
            "quantitative_forecast_count": len(_read_json(ProjectPaths.DATA_DIR / "beijing_sources" / "quantitative_forecasts.json")),
            "holiday_registry": str(ProjectPaths.DATA_DIR / "beijing_sources" / "holiday_calendar.json"),
            "agentic_scenario_registry": str(ProjectPaths.DATA_DIR / "beijing_sources" / "agentic_scenario_registry.json"),
        },
        "validation": validation,
        "usage_constraints": {
            "core_events": "full_window_observed_od_only_no_gravity_fallback",
            "post_event_activity_and_od": "evaluation_only",
            "rainwater_utilization": "not_drainage_capacity",
            "flood_risk_maps": "background_not_event_impacts",
            "news_and_local_impacts": "partial_evidence_not_citywide_ground_truth",
            "agentic_scenarios": "synthetic_experimental_contract_not_real_observation",
        },
    }
    target = output_path or ProjectPaths.DATA_DIR / "beijing_sources" / "research_asset_inventory.json"
    target.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
