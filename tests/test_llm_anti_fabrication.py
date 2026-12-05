"""Tests for FIX-2: Anti-fabrication verification of FeatureReport against executed ToolResults."""

import pytest

from urban_resilience.llm.schemas import FeatureQuality, FeatureReport, FeatureValue, ToolResult
from urban_resilience.orchestration.react_subagent import (
    DOMAIN_ALLOWED_FEATURES,
    validate_feature_report_against_tools,
)


def make_tool_result(call_id: str, tool_name: str, output: dict, status: str = "success") -> ToolResult:
    return ToolResult(
        call_id=call_id,
        tool=tool_name,
        args={},
        status=status,
        output=output,
        execution_time_seconds=0.01,
    )


def test_anti_fabrication_valid_report():
    """Valid report referencing actual tool results passes with status='complete'."""
    call_id = "call_entropy_01"
    tool_results = {
        call_id: make_tool_result(
            call_id=call_id,
            tool_name="compute_hourly_entropy",
            output={
                "region_id": "SZ_FT_CBD",
                "hourly_entropy": 0.842,
                "uniformity_ratio": 0.450,
            },
        )
    }

    report = FeatureReport(
        agent="temporal",
        region_id="SZ_FT_CBD",
        status="complete",
        features={
            "hourly_entropy": FeatureValue(name="hourly_entropy", value=0.842, evidence_refs=[call_id]),
            "uniformity_ratio": FeatureValue(name="uniformity_ratio", value=0.450, evidence_refs=[call_id]),
        },
        quality=FeatureQuality(data_freshness_hours=0.0),
    )

    validated = validate_feature_report_against_tools(
        report=report,
        executed_call_ids=[call_id],
        tool_results=tool_results,
        required_features={"hourly_entropy"},
        allowed_features=DOMAIN_ALLOWED_FEATURES["temporal"] | {"uniformity_ratio"},
    )

    assert validated.status == "complete"
    assert "hourly_entropy" in validated.features
    assert validated.quality.evidence_coverage == 1.0


def test_anti_fabrication_fabricated_number_degrades_status():
    """LLM hallucinating a number not present in tool output is degraded to insufficient."""
    call_id = "call_entropy_02"
    tool_results = {
        call_id: make_tool_result(
            call_id=call_id,
            tool_name="compute_hourly_entropy",
            output={
                "region_id": "SZ_FT_CBD",
                "hourly_entropy": 0.842,
            },
        )
    }

    # LLM claims hourly_entropy is 0.999 instead of 0.842
    report = FeatureReport(
        agent="temporal",
        region_id="SZ_FT_CBD",
        status="complete",
        features={
            "hourly_entropy": FeatureValue(name="hourly_entropy", value=0.999, evidence_refs=[call_id]),
        },
    )

    validated = validate_feature_report_against_tools(
        report=report,
        executed_call_ids=[call_id],
        tool_results=tool_results,
        required_features={"hourly_entropy"},
        allowed_features=DOMAIN_ALLOWED_FEATURES["temporal"],
    )

    assert validated.status == "insufficient"
    assert any("does not match tool output" in lim for lim in validated.limitations)


def test_anti_fabrication_dangling_call_id_rejected():
    """LLM citing a non-existent or unexecuted call_id is rejected with validation failure."""
    tool_results = {}  # No tools executed

    report = FeatureReport(
        agent="temporal",
        region_id="SZ_FT_CBD",
        status="complete",
        features={
            "hourly_entropy": FeatureValue(name="hourly_entropy", value=0.842, evidence_refs=["non_existent_call_id"]),
        },
    )

    with pytest.raises(ValueError) as exc_info:
        validate_feature_report_against_tools(
            report=report,
            executed_call_ids=[],
            tool_results=tool_results,
            required_features={"hourly_entropy"},
            allowed_features=DOMAIN_ALLOWED_FEATURES["temporal"],
        )

    assert "references unexecuted call_id" in str(exc_info.value)


def test_anti_fabrication_missing_required_features_degrades_status():
    """Omitting required domain features results in status='insufficient'."""
    call_id = "call_quality_01"
    tool_results = {
        call_id: make_tool_result(
            call_id=call_id,
            tool_name="inspect_data_quality",
            output={
                "region_id": "SZ_FT_CBD",
                "missing_rate": 0.0,
            },
        )
    }

    # Missing required 'hourly_entropy'
    report = FeatureReport(
        agent="temporal",
        region_id="SZ_FT_CBD",
        status="complete",
        features={
            "missing_rate": FeatureValue(name="missing_rate", value=0.0, evidence_refs=[call_id]),
        },
    )

    validated = validate_feature_report_against_tools(
        report=report,
        executed_call_ids=[call_id],
        tool_results=tool_results,
        required_features={"hourly_entropy"},
        allowed_features=DOMAIN_ALLOWED_FEATURES["temporal"],
    )

    assert validated.status == "insufficient"
    assert any("missing required features" in lim.lower() for lim in validated.limitations)


@pytest.mark.parametrize("model_status", ["insufficient", "failed"])
def test_model_negative_status_is_overridden_only_by_complete_tool_evidence(model_status):
    call_id = "call_autocorr"
    report = FeatureReport(
        agent="predictability",
        region_id="BJ_DONGCHENG",
        status=model_status,
        features={"autocorr_lag1": FeatureValue(name="autocorr_lag1", value=0.8793, evidence_refs=[call_id])},
    )
    tool_results = {call_id: make_tool_result(call_id, "compute_autocorr_lags", {"autocorr_lag1": 0.8793})}

    validated = validate_feature_report_against_tools(
        report=report,
        executed_call_ids=[call_id],
        tool_results=tool_results,
        required_features={"autocorr_lag1"},
        allowed_features=DOMAIN_ALLOWED_FEATURES["predictability"],
    )

    assert validated.status == "complete"
    assert any(f"Original model status '{model_status}'" in lim for lim in validated.limitations)


@pytest.mark.parametrize("model_status", ["insufficient", "failed"])
def test_failed_tool_reference_cannot_be_upgraded(model_status):
    call_id = "failed_call"
    report = FeatureReport(
        agent="predictability",
        region_id="BJ_DONGCHENG",
        status=model_status,
        features={"autocorr_lag1": FeatureValue(name="autocorr_lag1", value=0.8793, evidence_refs=[call_id])},
    )
    tool_results = {
        call_id: make_tool_result(call_id, "compute_autocorr_lags", {"autocorr_lag1": 0.8793}, status="error")
    }

    validated = validate_feature_report_against_tools(
        report=report,
        executed_call_ids=[call_id],
        tool_results=tool_results,
        required_features={"autocorr_lag1"},
        allowed_features=DOMAIN_ALLOWED_FEATURES["predictability"],
    )

    assert validated.status == "insufficient"
    assert any("failed status" in lim for lim in validated.limitations)


@pytest.mark.parametrize("model_status", ["insufficient", "failed"])
def test_missing_required_feature_cannot_be_upgraded(model_status):
    call_id = "call_variance"
    report = FeatureReport(
        agent="predictability",
        region_id="BJ_DONGCHENG",
        status=model_status,
        features={"variance": FeatureValue(name="variance", value=0.2, evidence_refs=[call_id])},
    )
    tool_results = {call_id: make_tool_result(call_id, "compute_variance", {"variance": 0.2})}

    validated = validate_feature_report_against_tools(
        report=report,
        executed_call_ids=[call_id],
        tool_results=tool_results,
        required_features={"autocorr_lag1"},
        allowed_features=DOMAIN_ALLOWED_FEATURES["predictability"],
    )

    assert validated.status == "insufficient"
    assert any("Missing required features" in lim for lim in validated.limitations)


@pytest.mark.parametrize("model_status", ["insufficient", "failed"])
def test_empty_report_cannot_be_upgraded(model_status):
    report = FeatureReport(
        agent="predictability",
        region_id="BJ_DONGCHENG",
        status=model_status,
        features={},
    )

    validated = validate_feature_report_against_tools(
        report=report,
        executed_call_ids=[],
        tool_results={},
        required_features={"autocorr_lag1"},
        allowed_features=DOMAIN_ALLOWED_FEATURES["predictability"],
    )

    assert validated.status == "insufficient"
    assert any("no extracted features" in lim for lim in validated.limitations)


def test_fabricated_feature_stripped_from_insufficient_report():
    from urban_resilience.orchestration.react_subagent import feature_reports_to_agent_evidence

    call_id = "call_entropy"
    report = FeatureReport(
        agent="temporal",
        region_id="SZ_FT_CBD",
        status="complete",
        features={
            "hourly_entropy": FeatureValue(name="hourly_entropy", value=0.84, evidence_refs=[call_id]),
            "peak_concentration": FeatureValue(name="peak_concentration", value=0.99, evidence_refs=[call_id]),
        },
    )
    tool_results = {
        call_id: make_tool_result(
            call_id,
            "compute_hourly_entropy",
            {"hourly_entropy": 0.84, "peak_concentration": 0.30},
        )
    }

    validated = validate_feature_report_against_tools(
        report=report,
        executed_call_ids=[call_id],
        tool_results=tool_results,
        required_features={"hourly_entropy"},
        allowed_features=DOMAIN_ALLOWED_FEATURES["temporal"],
    )

    assert validated.status == "insufficient"
    assert "hourly_entropy" in validated.features
    assert "peak_concentration" not in validated.features
    evidence = feature_reports_to_agent_evidence("temporal", {"SZ_FT_CBD": validated})
    assert "peak_concentration" not in evidence.zone_metrics["SZ_FT_CBD"]


def test_audit_recovery_limitations_preserve_confidence_when_complete():
    from urban_resilience.orchestration.react_subagent import feature_reports_to_agent_evidence

    report = FeatureReport(
        agent="temporal",
        region_id="SZ_FT_CBD",
        status="complete",
        features={
            "hourly_entropy": FeatureValue(name="hourly_entropy", value=0.80, evidence_refs=["c1"]),
            "peak_concentration": FeatureValue(name="peak_concentration", value=0.35, evidence_refs=["c2"]),
        },
        limitations=[
            "Original model status 'insufficient' was replaced by deterministic validation: ...",
            "format_recovery: model returned bare region_id 1 time(s); metrics synthesized only from executed tool observations.",
        ],
    )
    evidence = feature_reports_to_agent_evidence("temporal", {"SZ_FT_CBD": report}, default_confidence=0.90)
    assert evidence.potential_anomalies == []
    assert evidence.confidence == pytest.approx(0.90)


def test_observation_synthesis_populates_quality_and_audit_counts():
    from urban_resilience.data.mobility_loader import MobilityNetworkLoader
    from urban_resilience.data.spatial_loader import UrbanSpatialDataLoader
    from urban_resilience.llm.client import MockLLMClient
    from urban_resilience.orchestration.react_subagent import TemporalSubagentLLM

    ctx = UrbanSpatialDataLoader(city_name="Shenzhen").load_context()
    mob = MobilityNetworkLoader(ctx, random_seed=42).generate_mobility_dataset(total_hours=48)
    client = MockLLMClient()
    client.enqueue_response(
        {
            "action": "call_tool",
            "tool_call": {"call_id": "c1", "tool": "compute_hourly_entropy", "args": {"region_id": "SZ_FT_CBD"}},
        }
    )
    client.enqueue_response({"action": "final", "feature_report": None})

    subagent = TemporalSubagentLLM(ctx, mob, client)
    report = subagent.execute_react_cycle_for_region("SZ_FT_CBD", task_id="obs_synth_test")
    assert report.status == "complete"
    assert report.quality.coverage == pytest.approx(1.0)
    assert subagent.feature_value_count == len(report.features)
    assert subagent.feature_with_refs_count == len(report.features)
