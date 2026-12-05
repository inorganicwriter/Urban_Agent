"""Tests for Beijing auxiliary research assets and evaluation-only OD metrics."""

from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest

from urban_resilience.data.beijing_historical_context import find_historical_registry
from urban_resilience.data.beijing_research_assets import (
    load_event_research_assets,
    load_static_research_assets,
)
from urban_resilience.data.city_registry import load_city_context
from urban_resilience.llm.client import MockLLMClient
from urban_resilience.orchestration.react_subagent import TemporalSubagentLLM
from urban_resilience.validation.od_metrics import evaluate_observed_od


def test_registered_auxiliary_assets_have_explicit_semantics():
    assets = load_static_research_assets()
    assert len(assets["rainwater_utilization"]) == 16
    assert len(assets["flood_risk_background"]) == 10
    assert len(assets["agentic_scenarios"]) == 5
    assert assets["sources"]["agentic_scenarios"] == "agentic_scenario_registry.json"
    dongcheng = assets["rainwater_utilization"]["BJ_DONGCHENG"]
    assert dongcheng["interpretation"] == "rainwater_utilization_not_drainage_capacity"
    mentougou = assets["flood_risk_background"]["BJ_MENTOUGOU"]
    assert set(mentougou["map_types"]) == {
        "historical_waterlogging_points",
        "underpasses",
        "waterlogging_risk_distribution",
    }
    assert len(mentougou["files"]) == 3


def test_event_evidence_and_calendar_are_registered_without_leakage():
    assets = load_event_research_assets(
        "BJ_20240423_RAIN_HINDCAST",
        "2024-04-23T03:00:00+08:00",
        114,
        48,
    )
    assert assets["summary"]["event_evidence_count"] == 4
    assert assets["summary"]["quantitative_forecast_count"] == 0
    assert assets["summary"]["holiday_overlap_count"] == 0
    assert assets["usage"]["post_event_records"] == "evaluation_and_qualitative_review_only"


def test_historical_osm_registries_are_discoverable():
    assert find_historical_registry("BJ_20240423_RAIN_HINDCAST") is not None
    assert find_historical_registry("BJ_20240519_RAIN_HINDCAST") is not None
    assert find_historical_registry("BJ_20240621_RAIN_HINDCAST") is not None
    assert find_historical_registry("BJ_UNKNOWN") is None


def test_research_context_tool_exposes_auxiliary_assets():
    context = load_city_context("Beijing")
    agent = TemporalSubagentLLM(
        urban_context=context,
        mobility_network=SimpleNamespace(),
        llm_client=MockLLMClient(),
    )
    result = agent.tool_registry.execute(
        "inspect_research_context",
        {"region_id": "BJ_DONGCHENG"},
        context={"urban_context": context},
    )
    assert result.status == "success"
    assert result.data["rainwater_utilization"]["interpretation"] == "rainwater_utilization_not_drainage_capacity"


def test_od_metrics_use_pre_event_same_hour_reference(tmp_path: Path):
    zone_ids = ["BJ_DONGCHENG", "BJ_XICHENG"]
    rows = []
    for hour in range(28):
        for origin in zone_ids:
            for destination in zone_ids:
                flow = 1.0
                if origin == "BJ_DONGCHENG" and hour in (24, 25):
                    flow = 0.5
                elif origin == "BJ_DONGCHENG" and hour in (26, 27):
                    flow = 0.8
                rows.append(
                    {
                        "hour": hour,
                        "origin_zone_id": origin,
                        "destination_zone_id": destination,
                        "flow": flow,
                    }
                )
    pd.DataFrame(rows).to_csv(tmp_path / "od.csv", index=False)
    meta = SimpleNamespace(event_start_hour=24, total_hours=28, duration_hours=2)
    summary, frame = evaluate_observed_od(tmp_path, meta, zone_ids)
    dongcheng = frame.set_index("zone_id").loc["BJ_DONGCHENG"]
    assert dongcheng["event_flow_change_ratio"] == pytest.approx(-0.5)
    assert dongcheng["recovery_flow_ratio"] == pytest.approx(0.8)
    assert summary["evaluation_only"] is True
    assert summary["reference"] == "last_24h_pre_event_same_hour_cycle"


def test_research_asset_inventory_is_complete(tmp_path: Path):
    from urban_resilience.data.beijing_research_assets import build_research_asset_inventory

    output = tmp_path / "inventory.json"
    inventory = build_research_asset_inventory(output)
    assert output.is_file()
    assert inventory["city"] == "Beijing"
    assert inventory["static_context"]["rainwater_districts"] == 16
    assert inventory["static_context"]["agentic_scenario_count"] == 5
    assert len(inventory["historical_osm"]) == 3
    assert len(inventory["events"]) == 12  # includes BJ_20240525_RAIN_HINDCAST
    assert {event["validation_scope"] for event in inventory["events"]} >= {
        "od_mobility_hindcast",
        "non_event_control",
        "diagnostic",
    }
    assert inventory["auxiliary_sources"]["reliable_news_records"] == 56
    assert inventory["usage_constraints"]["post_event_activity_and_od"] == "evaluation_only"
