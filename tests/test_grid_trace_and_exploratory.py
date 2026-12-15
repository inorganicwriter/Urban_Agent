"""Pre-registration addendum 12: LLM traces, the single-shot baseline, both citywide gates, the no-impacts external
arm, and the run manifest's inputs. None of these may change a pre-registered conclusion."""

import hashlib
import io
import json

import pandas as pd
import pytest

from urban_resilience.grid.mechanism_agent import (
    LEARNED_NOTE,
    TOOLS,
    AreaCase,
    FixedMechanismPolicy,
    LLMMechanismPolicy,
    SingleShotMechanismPolicy,
    run_policy_batch,
    single_shot_prompt,
    summarise_batch,
    system_prompt,
    transcript_path,
)
from urban_resilience.grid.test_run import (
    EXTERNAL_ARM,
    ScriptedRuleClient,
    estimate_llm_cases,
    external_llm_arm,
    input_hashes,
    served_models,
)
from urban_resilience.grid.text_evidence import TextEvidence
from urban_resilience.llm.client import EnvironmentConfiguredLLMClient, MockLLMClient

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
CTX = {"city_rain_total_mm": 20.0, "placebos": 8, "city_shock_loss_z": 3.0, "city_shock_loss": 0.1}


def _case(area="a1", event="E", **evidence):
    return AreaCase(area, event, {**BASE, **evidence}, dict(CTX))


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def test_frozen_agent_prompt_is_unchanged():
    # addendum 10 froze the prompt; addendum 11 (D4) changed only the area description. Any other edit fails here.
    assert _sha(system_prompt()) == "5b010c64f056e1bab3e3b3c944a9a8408fadacfeea4497e83d5a2c6a1c98123e"
    main = system_prompt(tools=[*TOOLS, "learned_estimate"], tool_notes=LEARNED_NOTE)
    assert _sha(main) == "057354ffb6d92637662ffefea718e9e0f45a55ee7462dc531e98d12ab1059357"


def test_llm_trace_records_citations_calls_and_rejection_type():
    client = MockLLMClient()
    client.enqueue_response({"action": "call_tool", "tool": "redistribution"})
    cited = [{"call_id": "call_1_redistribution", "key": "neighbour_absorption", "value": 0.8}]
    client.enqueue_response(
        {"action": "final", "mechanism": "redistribution", "confidence": "medium", "evidence": cited}
    )
    policy = LLMMechanismPolicy(client)
    ok = policy.diagnose(_case(neighbour_absorption=0.8))
    assert ok.mechanism == "redistribution" and ok.rejection is None and ok.evidence == cited
    assert [c["tool"] for c in ok.calls] == ["redistribution"] and ok.calls[0]["output"]["neighbour_absorption"] == 0.8
    # system, user, tool request, tool output, final answer
    assert [m["role"] for m in ok.transcript] == ["system", "user", "assistant", "user", "assistant"]

    client.enqueue_response({"action": "call_tool", "tool": "redistribution"})
    client.enqueue_response(
        {"action": "final", "mechanism": "redistribution", "evidence": [{**cited[0], "value": 0.95}]}
    )
    bad = policy.diagnose(_case(neighbour_absorption=0.8))
    assert bad.rejected and bad.rejection == "citation_mismatch" and bad.problems and bad.mechanism == "unidentifiable"

    client.enqueue_response({"action": "final", "mechanism": "flooded", "evidence": []})
    assert policy.diagnose(_case()).rejection == "unknown_mechanism"
    client.enqueue_response({"action": "final", "mechanism": "postponement", "evidence": []})
    assert policy.diagnose(_case()).rejection == "missing_evidence"
    client.enqueue_response({"action": "think"})
    nothing = policy.diagnose(_case())
    assert nothing.rejection == "no_valid_final" and nothing.transcript and policy.rejections == 4


def test_batch_run_writes_trace_fields_and_transcripts(tmp_path):
    def source(event_id, memory):
        return [_case(a, event_id) for a in ("a", "b")]

    out = tmp_path / "llm.jsonl"
    frame = run_policy_batch(
        ["E"], lambda: LLMMechanismPolicy(ScriptedRuleClient()), out, workers=2, case_source=source
    )
    assert set(frame["rejection"].isna()) == {True} and all(
        len(c) == len(ScriptedRuleClient.ORDER) for c in frame["calls"]
    )
    assert all(len(e) == 1 for e in frame["evidence"])
    traces = [json.loads(line) for line in transcript_path(out).read_text(encoding="utf-8").splitlines()]
    assert {t["area_id"] for t in traces} == {"a", "b"} and traces[0]["messages"][0]["role"] == "system"
    summary = summarise_batch(frame)
    assert summary["rejections_by_type"] == {} and summary["mean_citations"] == 1.0

    fixed = tmp_path / "fixed.jsonl"
    rows = run_policy_batch(["E"], FixedMechanismPolicy, fixed, workers=1, case_source=source)
    assert not transcript_path(fixed).exists() and all(c == [] for c in rows["calls"])


@pytest.mark.parametrize(
    "evidence",
    [{}, {"rel_shock_loss_z": 1.0}, {"rebound_ratio": 0.8}, {"e_rain_total_mm": 15.0}, {"identifiable": False}],
)
def test_single_shot_baseline_sees_every_tool_once(evidence):
    client = ScriptedRuleClient()
    tool = lambda case: {"predicted_mechanism": "postponement", "probability": 0.7}  # noqa: E731
    policy = SingleShotMechanismPolicy(client, extra_tools={"learned_estimate": tool}, tool_notes=LEARNED_NOTE)
    case = _case(**evidence)
    d = policy.diagnose(case)
    assert policy.name == "llm_single_shot_learned_estimate"
    assert d.mechanism == FixedMechanismPolicy().diagnose(case).mechanism and not d.rejected
    assert d.tools_called == [*TOOLS, "learned_estimate"] and len(d.transcript) == 3


def test_single_shot_prompt_shares_the_definitions_and_checks_citations():
    tools = [*TOOLS, "learned_estimate"]
    shot = single_shot_prompt(tools, LEARNED_NOTE)
    head = system_prompt(tools=tools, tool_notes=LEARNED_NOTE).split("How to investigate:")[0]
    assert shot.startswith(head) and "How to investigate" not in shot and "tool_outputs" in shot
    client = MockLLMClient()
    client.enqueue_response(
        {
            "action": "final",
            "mechanism": "local_exposure_loss",
            "evidence": [{"call_id": "call_3_rain_exposure", "key": "local_rain_mm", "value": 99.0}],
        }
    )
    d = SingleShotMechanismPolicy(client).diagnose(_case())
    assert d.rejected and d.rejection == "citation_mismatch"


def test_estimate_counts_exploratory_arms():
    base = estimate_llm_cases(n_events=6, per_stratum=40, n_variants=3, memory_areas=150)
    more = estimate_llm_cases(6, 40, 3, 150, single_shot=True, external_cases=600)
    assert more["single_shot_cases"] == 6 * 6 * 40 and more["external_arm_cases"] == 600
    assert more["total_cases"] == base["total_cases"] + 1440 + 600
    assert more["approx_tokens"] > base["approx_tokens"]


def test_citywide_gate_reports_the_preregistered_metric(tmp_path, monkeypatch):
    import urban_resilience.grid.evaluation as evaluation

    path = tmp_path / "targets" / "E" / "1000m"
    path.mkdir(parents=True)
    placebo = {
        "status": "ok",
        "shock_loss_share_z2_event": 0.3,
        "shock_loss_share_z2_placebo": [0.01, 0.02, 0.05],
        "cumulative_loss_share_z2_event": 0.1,
        "cumulative_loss_share_z2_placebo": [0.2, 0.3, 0.4],
    }
    (path / "summary.json").write_text(json.dumps({"placebo": placebo}), encoding="utf-8")
    monkeypatch.setattr(evaluation, "GRID", tmp_path)
    current = evaluation.citywide_shock_gate("E")
    original = evaluation.citywide_shock_gate("E", metric="cumulative_loss")
    assert current["metric"] == "shock_loss" and current["passed"]
    assert original["metric"] == "cumulative_loss" and not original["passed"]
    assert not evaluation.citywide_shock_gate("E", metric="rel_shock_loss")["passed"]


def test_external_arm_samples_by_record_status_and_hides_impacts(tmp_path, monkeypatch):
    import urban_resilience.grid.build as build
    import urban_resilience.grid.mechanism_agent as agent
    import urban_resilience.grid.targets as targets

    start = pd.Timestamp("2024-05-24 23:00", tz="Asia/Shanghai")

    class Spec:
        event_id, onset, shock_end, horizon_hours = "E", start, start + pd.Timedelta(hours=18), 48

    ids = [f"u{i}" for i in range(6)]
    cells = pd.DataFrame(
        {"longitude": [116.30 + 0.2 * i for i in range(6)], "latitude": [39.95] * 6},
        index=pd.Index(ids, name="unit_id"),
    )
    impacts = pd.DataFrame(
        {"report_time": ["2024-05-25 03:00", "2024-05-25 04:00"], "lon": [116.30, 116.50], "lat": [39.95, 39.95]}
    )
    ip = tmp_path / "impacts.csv"
    impacts.assign(crs="GCJ-02").to_csv(ip, index=False)
    text = TextEvidence.load(tmp_path / "none.csv", ip)
    seen = []

    def fake_cases(event_id, panel="1000m", memory=None, city_rain_total_mm=None, text=None, include_impacts=True):
        seen.append((text is not None, include_impacts))
        return [_case(a, event_id) for a in ids]

    monkeypatch.setattr(targets, "load_grid_events", lambda eligible_only=True: [Spec()])
    monkeypatch.setattr(build, "load_panel", lambda scale: type("P", (), {"cells": cells})())
    monkeypatch.setattr(agent, "build_area_cases", fake_cases)
    learned = type("L", (), {"as_tool": lambda self: (lambda case: {"predicted_mechanism": "x", "probability": 0.5})})()
    arm = external_llm_arm(["E"], tmp_path, ScriptedRuleClient, learned, text, per_group=2)
    assert arm["design"]["E"] == {"with_record": 2, "without_record": 2} and arm["areas"] == 4
    assert {"u0", "u1"} <= set(arm["sample"]["E"])
    assert (True, False) in seen  # the agent's cases carry warnings but never impact records
    records = [json.loads(line) for line in (tmp_path / f"{EXTERNAL_ARM}.jsonl").read_text().splitlines()]
    assert len(records) == 4 and all("memory" not in r["tools"] for r in records)
    assert external_llm_arm(["E"], tmp_path, ScriptedRuleClient, learned, TextEvidence())["status"]


def test_manifest_inputs_and_served_models(tmp_path, monkeypatch):
    hashes = input_hashes([])
    assert "data/beijing_sources/grid_events.json" in hashes and all(len(v) == 64 for v in hashes.values())
    (tmp_path / "a.jsonl").write_text(
        json.dumps({"served_models": {"m|fp1": 2}}) + "\n" + json.dumps({"served_models": {"m|fp1": 1}}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "a.transcripts.jsonl").write_text(json.dumps({"served_models": {"x": 9}}) + "\n", encoding="utf-8")
    assert served_models(tmp_path) == {"m|fp1": 3}

    body = {
        "model": "deepseek-chat-v9",
        "system_fingerprint": "fp_1",
        "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        "choices": [{"message": {"content": '{"action": "final"}'}}],
    }

    class Response(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    monkeypatch.setenv("URBAN_LLM_API_KEY", "test-key")
    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=0: Response(json.dumps(body).encode()))
    client = EnvironmentConfiguredLLMClient(default_model="deepseek-chat")
    assert client.complete_json([{"role": "user", "content": "x"}]) == {"action": "final"}
    assert client.served_models == {"deepseek-chat-v9|fp_1": 1} and client.token_usage["total_tokens"] == 4
