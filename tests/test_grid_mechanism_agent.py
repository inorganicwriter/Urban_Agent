"""Mechanism-investigation agent: rule tree, anti-fabrication, memory across events, resumable batch runs."""

import numpy as np
import pandas as pd

from urban_resilience.grid.mechanism_agent import (
    AreaCase,
    EvidenceLedger,
    FixedMechanismPolicy,
    LLMMechanismPolicy,
    RandomMechanismPolicy,
    event_identifiability,
    run_policy_batch,
    sample_areas,
    stratified_sample,
    summarise_batch,
    system_prompt,
)
from urban_resilience.llm.client import MockLLMClient

BASE = {
    "identifiable": True,
    "supported_share": 1.0,
    "expected_mean": 500.0,
    "shock_loss": 0.3,
    "std_excess_shock_loss": 3.0,
    "excess_rel_shock_loss": 0.2,
    "rel_shock_loss_z": 3.0,
    "e_rain_total_mm": 40.0,
    "neighbour_absorption": 0.1,
    "neighbour_gain": 0.02,
    "neighbour_gain_z": 3.0,
    "rebound_ratio": 0.1,
    "rebound_gain": 0.02,
    "rebound_gain_z": 3.0,
}


def _case(city_z=3.0, city_loss=0.1, **evidence):
    return AreaCase(
        "a1",
        "E",
        {**BASE, **evidence},
        {"city_rain_total_mm": 20.0, "placebos": 8, "city_shock_loss_z": city_z, "city_shock_loss": city_loss},
    )


def test_rule_tree_mechanisms():
    fixed = FixedMechanismPolicy()
    assert fixed.diagnose(_case()).mechanism == "local_exposure_loss"
    assert fixed.diagnose(_case(neighbour_absorption=0.8)).mechanism == "redistribution"
    assert fixed.diagnose(_case(rebound_ratio=0.7)).mechanism == "postponement"
    # a large ratio whose gain ordinary days also show (low placebo z) is not read as a mechanism
    assert fixed.diagnose(_case(rebound_ratio=0.7, rebound_gain_z=0.5)).mechanism == "local_exposure_loss"
    assert fixed.diagnose(_case(neighbour_absorption=0.8, neighbour_gain_z=1.0)).mechanism == "local_exposure_loss"
    assert fixed.diagnose(_case(excess_rel_shock_loss=-0.1)).mechanism == "citywide_avoidance"
    # a loss beyond the city without heavier local rain is sensitivity, not exposure
    light = fixed.diagnose(_case(e_rain_total_mm=15.0))
    assert light.mechanism == "functional_sensitivity_loss" and light.confidence == "medium"  # land use was read
    assert fixed.diagnose(_case(e_rain_total_mm=np.nan)).mechanism == "unidentifiable"
    assert fixed.diagnose(_case(excess_rel_shock_loss=np.nan)).mechanism == "unidentifiable"
    # not beyond the city: a citywide loss (city-level z) or nothing notable; the area's own z is only context
    assert fixed.diagnose(_case(rel_shock_loss_z=1.5)).mechanism == "citywide_avoidance"
    assert fixed.diagnose(_case(rel_shock_loss_z=1.5, city_z=0.5)).mechanism == "no_notable_effect"
    assert fixed.diagnose(_case(rel_shock_loss_z=1.5, city_z=np.nan)).mechanism == "unidentifiable"
    # a significant but negligible citywide shift is not a citywide loss
    assert fixed.diagnose(_case(rel_shock_loss_z=1.5, city_loss=0.005)).mechanism == "no_notable_effect"
    assert (
        fixed.diagnose(_case(rel_shock_loss_z=1.5, std_excess_shock_loss=9.0, city_z=0.5)).mechanism
        == "no_notable_effect"
    )
    assert fixed.diagnose(_case(identifiable=False)).mechanism == "unidentifiable"
    thin = AreaCase("a1", "E", BASE, {"city_rain_total_mm": 20.0, "placebos": 2})
    assert fixed.diagnose(thin).mechanism == "unidentifiable"


def test_random_policy_is_seeded_and_partial():
    a = RandomMechanismPolicy(seed=3).diagnose(_case())
    b = RandomMechanismPolicy(seed=3).diagnose(_case())
    assert a.tools_called == b.tools_called and len(a.tools_called) == 4


def test_llm_policy_accepts_cited_and_rejects_fabricated():
    client = MockLLMClient()
    client.enqueue_response({"action": "call_tool", "tool": "redistribution"})
    client.enqueue_response(
        {
            "action": "final",
            "mechanism": "redistribution",
            "confidence": "medium",
            "evidence": [{"call_id": "call_1_redistribution", "key": "neighbour_absorption", "value": 0.8}],
        }
    )
    policy = LLMMechanismPolicy(client)
    ok = policy.diagnose(_case(neighbour_absorption=0.8))
    assert ok.mechanism == "redistribution" and not ok.rejected
    client.enqueue_response({"action": "call_tool", "tool": "redistribution"})
    client.enqueue_response(
        {
            "action": "final",
            "mechanism": "redistribution",
            "confidence": "high",
            "evidence": [{"call_id": "call_1_redistribution", "key": "neighbour_absorption", "value": 0.95}],
        }
    )
    bad = policy.diagnose(_case(neighbour_absorption=0.8))
    assert bad.rejected and bad.mechanism == "unidentifiable" and policy.rejections == 1
    client.enqueue_response({"action": "final", "mechanism": "flooded", "evidence": []})
    assert policy.diagnose(_case()).rejected


def test_memory_tool_reports_previous_events():
    case = AreaCase("a1", "E2", BASE, {"placebos": 8}, memory=[{"event_id": "E1", "mechanism": "postponement"}])
    ledger = EvidenceLedger(case)
    _, out = ledger.call("memory")
    assert out["previous_events"] == 1 and "E1:postponement" in out["previous_mechanisms"]
    _, ctx = ledger.call("event_context")
    assert "unavailable" in ctx["warning_text"]
    assert ledger.verify([{"call_id": "call_1_memory", "key": "previous_events", "value": 1}]) == []
    assert np.isnan(EvidenceLedger(AreaCase("x", "E", {}, {})).call("rain_exposure")[1]["local_rain_mm"])


def test_llm_receives_null_for_nan_and_may_cite_it():
    client = MockLLMClient()
    client.enqueue_response({"action": "call_tool", "tool": "rain_exposure"})
    client.enqueue_response(
        {
            "action": "final",
            "mechanism": "unidentifiable",
            "confidence": "low",
            "evidence": [{"call_id": "call_1_rain_exposure", "key": "local_rain_mm", "value": None}],
        }
    )
    d = LLMMechanismPolicy(client).diagnose(_case(e_rain_total_mm=np.nan))
    assert d.mechanism == "unidentifiable" and not d.rejected
    assert "functional_sensitivity_loss" in system_prompt() and "1.2" in system_prompt()


class _Flaky:
    """Fixed policy that fails once on one area, to exercise resumption."""

    name = "flaky"
    failed = set()

    def diagnose(self, case):
        if case.area_id == "b" and case.event_id not in self.failed:
            self.failed.add(case.event_id)
            raise RuntimeError("provider said sk-abcdefghijkl is invalid")
        return FixedMechanismPolicy().diagnose(case)


def test_batch_runner_resumes_and_feeds_memory(tmp_path):
    seen_memory = {}

    def source(event_id, memory):
        seen_memory[event_id] = {k: list(v) for k, v in memory.items()}
        return [AreaCase(a, event_id, dict(BASE), {"city_rain_total_mm": 20.0, "placebos": 8}) for a in ("a", "b", "c")]

    out = tmp_path / "runs.jsonl"
    _Flaky.failed = set()
    first = run_policy_batch(["E1", "E2"], _Flaky, out, workers=3, case_source=source)
    assert first["error"].notna().sum() == 2  # area b failed in both events
    assert "[redacted]" in first.loc[first["error"].notna(), "error"].iloc[0]
    assert "sk-abc" not in out.read_text(encoding="utf-8")
    assert seen_memory["E2"].keys() == {"a", "c"}  # failed cases are not remembered
    lines_before = len(out.read_text(encoding="utf-8").splitlines())
    second = run_policy_batch(["E1", "E2"], _Flaky, out, workers=3, case_source=source)
    assert len(out.read_text(encoding="utf-8").splitlines()) == lines_before + 2  # only the failures re-ran
    assert second["error"].isna().all() and len(second) == 6
    assert seen_memory["E2"]["b"] == [{"event_id": "E1", "mechanism": "local_exposure_loss"}]
    summary = summarise_batch(second)
    assert summary["cases"] == 6 and summary["errors"] == 0 and summary["mechanisms"] == {"local_exposure_loss": 6}

    only = run_policy_batch(["E3"], _Flaky, out, case_source=source, areas={"E3": ["c"]})
    assert list(only["area_id"]) == ["c"]


def test_stratified_sample_weights_cover_strata():
    ref = pd.DataFrame(
        {
            "event_id": ["E"] * 12,
            "area_id": [str(i) for i in range(12)],
            "mechanism": ["no_notable_effect"] * 10 + ["postponement"] * 2,
        }
    )
    sample = stratified_sample(ref, per_stratum=3, seed=1)
    assert sample.groupby("stratum").size().to_dict() == {"E|no_notable_effect": 3, "E|postponement": 2}
    assert np.isclose(sample["weight"].sum(), 12.0)
    assert sample.equals(stratified_sample(ref, per_stratum=3, seed=1))
    assert len(sample_areas(sample)["E"]) == 5


def test_event_level_identifiability_is_descriptive_only():
    summary = {
        "placebo": {
            "shock_loss_share_z2_event": 0.4,
            "shock_loss_share_z2_placebo": [0.1, 0.2, 0.3],
            "rel_shock_loss_share_z2_event": 0.1,
            "rel_shock_loss_share_z2_placebo": [0.2, 0.3],
        }
    }
    assert event_identifiability(summary) == {"shock_loss": True, "rel_shock_loss": False}
    # the flags no longer gate conclusions (the semi-synthetic test showed the rule removes most real signal)
    ctx = {"city_rain_total_mm": 20.0, "placebos": 8, "identifiable_metrics": event_identifiability(summary)}
    assert FixedMechanismPolicy().diagnose(AreaCase("a1", "E", BASE, ctx)).mechanism == "local_exposure_loss"
    _, quality = EvidenceLedger(AreaCase("a1", "E", BASE, ctx)).call("data_quality")
    assert not any(k.startswith("event_identifiable") for k in quality)


def test_llm_agent_can_use_a_learned_estimate_tool():
    client = MockLLMClient()
    client.enqueue_response({"action": "call_tool", "tool": "learned_estimate"})
    client.enqueue_response(
        {
            "action": "final",
            "mechanism": "postponement",
            "confidence": "medium",
            "evidence": [{"call_id": "call_1_learned_estimate", "key": "probability", "value": 0.8}],
        }
    )
    tool = lambda case: {"predicted_mechanism": "postponement", "probability": 0.8}  # noqa: E731
    policy = LLMMechanismPolicy(client, extra_tools={"learned_estimate": tool}, tool_notes="learned_estimate: test")
    d = policy.diagnose(_case())
    assert d.mechanism == "postponement" and d.tools_called == ["learned_estimate"] and not d.rejected
    assert policy.name == "llm_agent_learned_estimate"
    assert "learned_estimate" in system_prompt(tools=list(policy.tools), tool_notes="learned_estimate: test")


def test_ablation_switches_change_prompt_and_tools():
    full = system_prompt()
    assert "When evidence conflicts" in full and "4. Never call a tool twice" in full
    reduced = system_prompt(conflict_step=False)
    assert "When evidence conflicts" not in reduced and "3. Never call a tool twice" in reduced
    policy = LLMMechanismPolicy(MockLLMClient(), drop_tools=("memory", "event_context"), conflict_step=False)
    assert "memory" not in policy.tools and "event_context" not in policy.tools
    assert policy.name == "llm_agent_no_memory_no_event_context_no_conflict_step"
