"""Tests for Beijing hindcast event metadata semantics."""

from datetime import datetime, timezone
import json

import pandas as pd
import pytest

from urban_resilience.config import ProjectPaths
from urban_resilience.data.beijing_event_builder import CANDIDATES, is_within_od_observation_period
from urban_resilience.data.beijing_loader import BeijingSpatialDataLoader
from urban_resilience.data.external_loader import ExternalDataLoader, ExternalEventMeta


def test_hindcast_accepts_observed_weather_timestamp():
    meta = ExternalEventMeta(
        event_id="BJ_TEST_HINDCAST",
        city_name="Beijing",
        hazard_type="rainstorm",
        start_time=datetime(2024, 5, 19, 9, tzinfo=timezone.utc),
        end_time=datetime(2024, 5, 20, 3, tzinfo=timezone.utc),
        forecast_available_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        lead_time_hours=12,
        duration_hours=18,
        total_hours=120,
        event_start_hour=48,
        peak_intensity=0.6,
        hazard_distribution={"BJ_DONGCHENG": 0.7},
        hazard_forecast_source="Open-Meteo Historical / ERA5",
        hazard_forecast_available_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        role="test",
        data_kind="observed",
        provenance_status="verified",
        input_mode="observed_hindcast",
    )
    assert meta.input_mode == "observed_hindcast"
    assert meta.hazard_distribution["BJ_DONGCHENG"] == 0.7


def test_rainfall_summary_registry_uses_complete_event_ids():
    path = ProjectPaths.DATA_DIR / "beijing_sources" / "event_rainfall_summaries.json"
    registry = json.loads(path.read_text(encoding="utf-8"))
    candidate_ids = {candidate["event_id"] for candidate in CANDIDATES}
    assert set(registry) <= candidate_ids
    assert all(record["event_id"] == event_id for event_id, record in registry.items())


def test_quantitative_forecast_references_and_time_order():
    path = ProjectPaths.DATA_DIR / "beijing_sources" / "quantitative_forecasts.json"
    registry = json.loads(path.read_text(encoding="utf-8"))
    referenced = {
        source_id: candidate["event_id"]
        for candidate in CANDIDATES
        for source_id in candidate.get("quantitative_forecast_ids", [])
    }
    assert referenced
    for source_id, event_id in referenced.items():
        record = registry[source_id]
        assert record["event_id"] == event_id
        assert record["issued_at"] < record["valid_to"]
        assert record["input_mode"] == "ex_ante_quantitative_warning"


def test_main_analysis_is_limited_to_od_coverage_period():
    assert is_within_od_observation_period("2024-05-19T09:00:00+08:00")
    assert is_within_od_observation_period("2024-05-31T23:45:00+08:00")
    assert not is_within_od_observation_period("2024-06-01T00:00:00+08:00")


def test_full_analysis_window_must_be_inside_registered_od_coverage():
    loader = BeijingSpatialDataLoader()
    loader.validate_od_analysis_window(pd.Timestamp("2024-05-12T09:00:00+08:00"), 234)
    loader.validate_od_analysis_window(pd.Timestamp("2024-04-21T03:00:00+08:00"), 114)
    with pytest.raises(ValueError, match="exceeds registered OD coverage"):
        loader.validate_od_analysis_window(pd.Timestamp("2024-05-22T11:00:00+08:00"), 234)
    with pytest.raises(ValueError, match="exceeds registered OD coverage"):
        loader.validate_od_analysis_window(pd.Timestamp("2023-12-31T23:00:00+08:00"), 48)


def test_core_od_contract_requires_complete_observed_matrices(tmp_path):
    meta = ExternalEventMeta(
        event_id="BJ_CORE_OD_TEST",
        city_name="Beijing",
        hazard_type="rainstorm",
        start_time=datetime(2024, 5, 19, 9, tzinfo=timezone.utc),
        end_time=datetime(2024, 5, 19, 10, tzinfo=timezone.utc),
        forecast_available_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        lead_time_hours=12,
        duration_hours=1,
        total_hours=2,
        event_start_hour=1,
        peak_intensity=0.5,
        role="calibration",
        data_kind="observed",
        provenance_status="verified",
        input_mode="observed_hindcast",
        validation_scope="od_mobility_hindcast",
        require_observed_od=True,
        component_provenance={
            "mobility": {"status": "verified"},
            "od": {"status": "verified", "full_analysis_window": True},
            "weather": {"mode": "observed_hindcast"},
        },
    )
    od = pd.DataFrame(
        [
            {"hour": hour, "origin_zone_id": "BJ_DONGCHENG", "destination_zone_id": "BJ_DONGCHENG", "flow": 10.0}
            for hour in range(2)
        ]
    )
    od.to_csv(tmp_path / "od.csv", index=False)
    loader = ExternalDataLoader(target_zones={"BJ_DONGCHENG"})
    provenance = {"checksums": {"od.csv": "registered"}}
    loader._validate_core_od_contract(tmp_path, meta, provenance)

    od.iloc[:1].to_csv(tmp_path / "od.csv", index=False)
    with pytest.raises(ValueError, match="must cover every analysis hour"):
        loader._validate_core_od_contract(tmp_path, meta, provenance)


def test_core_od_scope_rejects_non_beijing_and_ex_ante_events():
    base = dict(
        event_id="BJ_CORE_OD_TEST",
        city_name="Beijing",
        hazard_type="rainstorm",
        start_time=datetime(2024, 5, 19, 9, tzinfo=timezone.utc),
        end_time=datetime(2024, 5, 20, 3, tzinfo=timezone.utc),
        forecast_available_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        lead_time_hours=12,
        duration_hours=18,
        total_hours=66,
        event_start_hour=48,
        peak_intensity=0.5,
        role="calibration",
        data_kind="observed",
        provenance_status="verified",
        input_mode="observed_hindcast",
        validation_scope="od_mobility_hindcast",
        require_observed_od=True,
    )
    with pytest.raises(ValueError, match="restricted to Beijing"):
        ExternalEventMeta(**{**base, "city_name": "Shenzhen"})
    with pytest.raises(ValueError, match="observed_hindcast"):
        ExternalEventMeta(
            **{
                **base,
                "input_mode": "ex_ante_forecast",
                "forecast_available_time": datetime(2024, 5, 18, 0, tzinfo=timezone.utc),
            }
        )


def test_core_hindcast_uses_complete_raw_zone_hour_weather(tmp_path):
    meta = ExternalEventMeta(
        event_id="BJ_WEATHER_TEST",
        city_name="Beijing",
        hazard_type="rainstorm",
        start_time=datetime(2024, 5, 19, 9, tzinfo=timezone.utc),
        end_time=datetime(2024, 5, 19, 11, tzinfo=timezone.utc),
        forecast_available_time=datetime(2026, 1, 1, tzinfo=timezone.utc),
        lead_time_hours=12,
        duration_hours=2,
        total_hours=3,
        event_start_hour=1,
        peak_intensity=0.0,
        role="calibration",
        data_kind="observed",
        provenance_status="verified",
        input_mode="observed_hindcast",
        validation_scope="od_mobility_hindcast",
        require_observed_od=True,
    )
    weather = pd.DataFrame(
        [
            {"timestamp": "2024-05-19T09:00:00+00:00", "zone_id": "BJ_DONGCHENG", "precipitation": 0.0},
            {"timestamp": "2024-05-19T10:00:00+00:00", "zone_id": "BJ_DONGCHENG", "precipitation": 40.0},
        ]
    )
    weather.to_csv(tmp_path / "weather.csv", index=False)
    loader = ExternalDataLoader(target_zones={"BJ_DONGCHENG"})
    hazard, complete = loader._load_hazard_series(tmp_path / "weather.csv", meta)
    assert complete is True
    assert hazard["BJ_DONGCHENG"].tolist() == [0.0, 0.0, 1.0]

    weather.iloc[:1].to_csv(tmp_path / "weather.csv", index=False)
    with pytest.raises(ValueError, match="Incomplete event weather"):
        loader._load_hazard_series(tmp_path / "weather.csv", meta)


def test_core_rain_events_follow_weather_only_selection_rule():
    from urban_resilience.data.beijing_event_builder import CORE_OD_EVENT_IDS

    by_id = {candidate["event_id"]: candidate for candidate in CANDIDATES}
    assert CORE_OD_EVENT_IDS <= set(by_id)
    # Every core event must sit inside OD coverage and be a calibration event until a frozen test set exists.
    for event_id in CORE_OD_EVENT_IDS:
        candidate = by_id[event_id]
        assert is_within_od_observation_period(f"{candidate['date']}T23:00:00+08:00")
        assert candidate["role"] == "calibration"
    selection = by_id["BJ_20240525_RAIN_HINDCAST"]["selection"]
    assert selection["outcome_inspected_before_registration"] is True
    assert max(selection["noaa_airport_daily_precip_mm"], selection["era5_district_daily_max_mm"]) >= 25.0


def test_build_beijing_events_rejects_unknown_event_ids():
    import pytest

    from urban_resilience.data.beijing_event_builder import build_beijing_events

    with pytest.raises(ValueError, match="Unknown event ids"):
        build_beijing_events(["BJ_19990101_NOT_REGISTERED"])
