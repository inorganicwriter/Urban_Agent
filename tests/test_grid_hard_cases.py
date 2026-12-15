"""H-B hard cases in the test run (addenda 4 and 13): trace, paired comparison, resumable batch, offline stand-in."""

import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from urban_resilience.grid.agentic import (
    SYSTEM_PROMPT,
    FixedPolicy,
    LearnedRouter,
    LLMAgentPolicy,
    UnitCase,
    case_from_dict,
    case_to_dict,
    compare_controllers,
    load_hard_case_records,
    run_hard_case_batch,
)
from urban_resilience.grid.test_run import ScriptedRuleClient, estimate_llm_cases
from urban_resilience.llm.client import MockLLMClient

FROZEN_HARD_CASE_PROMPT = "a5589aa8639413726ef083c389248cc57ef9b11fe2827bbdea03295edf87febf"


def _case(unit_id="u1", **overrides):
    base = dict(
        unit_id=unit_id,
        base_pred=2.0,
        pred_a=0.5,
        neighbour_pred=0.2,
        residual_sd=1.0,
        features={
            "m_valid_days": 40.0,
            "h_rain_days": 3.0,
            "h_rain_response": -0.1,
            "m_entropy_workday": 0.9,
            "m_entropy_weekend": 0.8,
            "m_daytype_divergence": 0.1,
            "m_neighbour_sync": 0.6,
            "e_rain_total_mm": 20.0,
        },
        flags=["neighbour_conflict"],
        event_context={"median_valid_days": 40.0, "event_has_rain_history": True},
    )
    base.update(overrides)
    return UnitCase(**base)


def test_hard_case_prompt_is_frozen():
    assert hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest() == FROZEN_HARD_CASE_PROMPT


def test_llm_decision_keeps_a_trace_and_rejection_type():
    client = MockLLMClient()
    client.enqueue_response({"action": "call_tool", "tool": "neighbourhood"})
    client.enqueue_response(
        {
            "action": "final",
            "decision": "adjust",
            "value": 1.1,
            "evidence": [{"call_id": "call_1_neighbourhood", "key": "gap_in_sd", "value": 9.9}],
        }
    )
    d = LLMAgentPolicy(client).decide(_case())
    assert d.rejected and d.rejection == "citation_mismatch" and d.action == "keep" and d.value == 2.0
    assert d.problems and d.calls[0]["tool"] == "neighbourhood"
    assert [m["role"] for m in d.transcript] == ["system", "user", "assistant", "user", "assistant"]


def test_malformed_evidence_is_a_rejection_not_a_crash():
    client = MockLLMClient()
    client.enqueue_response({"action": "final", "decision": "abstain", "evidence": "trust me"})
    d = LLMAgentPolicy(client).decide(_case())
    assert d.rejected and d.rejection == "citation_mismatch"


def test_no_final_reply_is_recorded():
    client = MockLLMClient()
    client.enqueue_response({"action": "nonsense"})
    d = LLMAgentPolicy(client).decide(_case())
    assert d.rejection == "no_valid_final" and d.transcript


def test_case_round_trip_keeps_nan():
    c = _case(features={"m_valid_days": float("nan")})
    back = case_from_dict(json.loads(json.dumps(case_to_dict(c))))
    assert np.isnan(back.features["m_valid_days"]) and back.base_pred == c.base_pred


def _decisions(llm_values, best_values, other_values, observed, abstain_llm=()):
    rows = []
    for i, obs in enumerate(observed):
        for policy, values in (("llm_agent", llm_values), ("fixed_order", best_values), ("random_order", other_values)):
            action = "abstain" if policy == "llm_agent" and i in abstain_llm else "adjust"
            rows.append(
                {
                    "event_id": "E",
                    "unit_id": f"u{i}",
                    "policy": policy,
                    "action": action,
                    "value": values[i],
                    "base_pred": 0.0,
                    "observed": obs,
                }
            )
    return pd.DataFrame(rows)


def test_compare_controllers_picks_best_baseline_and_decides():
    n = 60
    observed = np.ones(n)
    better = _decisions(np.full(n, 0.9), np.full(n, 0.5), np.zeros(n), observed)
    out = compare_controllers(better, baselines=("fixed_order", "random_order"), n_boot=200)
    assert out["best_non_llm"] == "fixed_order"
    assert out["decision"] == "supported" and out["mean_gain_difference"] > 0
    worse = _decisions(np.full(n, 0.1), np.full(n, 0.5), np.zeros(n), observed, abstain_llm=(0, 1))
    out = compare_controllers(worse, baselines=("fixed_order", "random_order"), n_boot=200)
    assert out["decision"] == "not_supported" and out["cases_both_kept"] == n - 2


def test_compare_controllers_without_llm_is_inconclusive():
    frame = _decisions(np.zeros(3), np.zeros(3), np.zeros(3), np.ones(3))
    frame = frame[frame["policy"] != "llm_agent"]
    assert compare_controllers(frame)["decision"] == "inconclusive"


def test_scripted_client_follows_the_rule_tree(tmp_path):
    cases = {"E1": [_case("u1"), _case("u2", features={"m_valid_days": 5.0})]}
    out = tmp_path / "llm_agent.jsonl"
    frame = run_hard_case_batch(cases, lambda: LLMAgentPolicy(ScriptedRuleClient()), out, workers=2)
    fixed = {c.unit_id: FixedPolicy().decide(c) for c in cases["E1"]}
    for rec in frame.to_dict("records"):
        assert rec["error"] is None and not rec["rejected"]
        assert rec["action"] == fixed[rec["unit_id"]].action
        assert rec["value"] == fixed[rec["unit_id"]].value
        assert rec["n_tools"] == 6
    assert (tmp_path / "llm_agent.transcripts.jsonl").is_file()


def test_batch_resumes_and_retries_errors(tmp_path):
    out = tmp_path / "run.jsonl"
    out.write_text(
        json.dumps({"event_id": "E1", "unit_id": "u1", "policy": "llm_agent", "error": None, "action": "keep"})
        + "\n"
        + json.dumps({"event_id": "E1", "unit_id": "u2", "policy": "llm_agent", "error": "Timeout"})
        + "\n",
        encoding="utf-8",
    )
    seen = []

    class Recorder:
        name = "llm_agent"

        def decide(self, case):
            seen.append(case.unit_id)
            return FixedPolicy().decide(case)

    run_hard_case_batch({"E1": [_case("u1"), _case("u2")]}, Recorder, out, workers=1)
    assert seen == ["u2"]
    assert load_hard_case_records(out)[("E1", "u2")]["error"] is None


def test_estimate_counts_hard_cases():
    without = estimate_llm_cases(6, 40, 3, 150)
    with_hb = estimate_llm_cases(6, 40, 3, 150, hard_cases=1200)
    assert with_hb["hard_cases"] == 1200
    assert with_hb["total_cases"] - without["total_cases"] == 1200
    assert with_hb["approx_tokens"] > without["approx_tokens"]


def test_router_labels_a_unit_by_its_own_event():
    """One unit, two events, opposite outcomes: each case keeps its own label (a merged dict would overwrite one)."""
    cases, observed = [], []
    for i in range(60):
        cases += [
            _case(f"u{i}", base_pred=2.0, neighbour_pred=0.2, pred_a=1.9),
            _case(f"u{i}", base_pred=2.0, neighbour_pred=1.0, pred_a=0.5),
        ]
        observed += [2.0, 1.25]  # event 1: keep is right; event 2: the no-mobility correction is right
    router = LearnedRouter().fit(cases, observed)
    assert router.decide(cases[0]).value == 2.0
    assert router.decide(cases[1]).value == 1.25


def test_router_rejects_unit_keyed_observations():
    with pytest.raises(ValueError):
        LearnedRouter().fit([_case()], {"u1": 1.0})
