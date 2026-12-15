"""Grid agentic layer: triage, tool ledger, controllers, anti-fabrication on LLM decisions."""

import numpy as np
import pandas as pd

from urban_resilience.grid.agentic import (
    FixedPolicy,
    LearnedRouter,
    LLMAgentPolicy,
    RandomPolicy,
    ToolLedger,
    UnitCase,
    build_cases,
    score_policy,
)
from urban_resilience.grid.evaluation import EventData
from urban_resilience.llm.client import MockLLMClient


def _case(**overrides):
    features = {
        "m_valid_days": 40.0,
        "h_rain_days": 3.0,
        "h_rain_response": -0.1,
        "m_entropy_workday": 0.9,
        "m_entropy_weekend": 0.8,
        "m_daytype_divergence": 0.1,
        "m_neighbour_sync": 0.6,
        "e_rain_total_mm": 20.0,
    }
    features.update(overrides.pop("features", {}))
    base = dict(
        unit_id="u1",
        base_pred=2.0,
        pred_a=0.5,
        neighbour_pred=0.2,
        residual_sd=1.0,
        features=features,
        flags=["neighbour_conflict"],
        event_context={"median_valid_days": 40.0, "event_has_rain_history": True},
    )
    base.update(overrides)
    return UnitCase(**base)


def test_ledger_verify_accepts_exact_citations_and_rejects_fabrication():
    ledger = ToolLedger(_case())
    call_id, output = ledger.call("neighbourhood")
    assert ledger.verify([{"call_id": call_id, "key": "gap_in_sd", "value": output["gap_in_sd"]}]) == []
    assert ledger.verify([{"call_id": call_id, "key": "gap_in_sd", "value": 9.9}])
    assert ledger.verify([{"call_id": "call_99_x", "key": "gap_in_sd", "value": 1.8}])


def test_fixed_policy_rules():
    shrink = FixedPolicy().decide(_case())
    assert shrink.action == "adjust" and shrink.value == 1.1  # halfway to neighbours (bounded within 1 sd)
    thin = FixedPolicy().decide(_case(features={"m_valid_days": 5.0}))
    assert thin.action == "abstain"
    calm = FixedPolicy().decide(_case(neighbour_pred=1.9, pred_a=1.8))
    assert calm.action == "keep" and calm.value == 2.0
    assert len(calm.tools_called) == 6


def test_random_policy_uses_fewer_tools_and_is_seeded():
    a = [RandomPolicy(seed=1).decide(_case()).tools_called for _ in range(1)]
    b = [RandomPolicy(seed=1).decide(_case()).tools_called for _ in range(1)]
    assert a == b and len(a[0]) == 3


def test_llm_agent_accepts_cited_decision_and_rejects_fabricated_one():
    client = MockLLMClient()
    client.enqueue_response({"action": "call_tool", "tool": "neighbourhood"})
    client.enqueue_response(
        {
            "action": "final",
            "decision": "adjust",
            "value": 1.1,
            "evidence": [{"call_id": "call_1_neighbourhood", "key": "gap_in_sd", "value": 1.8}],
            "rationale": "neighbours disagree",
        }
    )
    policy = LLMAgentPolicy(client)
    ok = policy.decide(_case())
    assert ok.action == "adjust" and abs(ok.value - 1.1) < 1e-9 and not ok.rejected
    client.enqueue_response({"action": "call_tool", "tool": "neighbourhood"})
    client.enqueue_response(
        {
            "action": "final",
            "decision": "adjust",
            "value": 0.0,
            "evidence": [{"call_id": "call_1_neighbourhood", "key": "gap_in_sd", "value": 3.0}],
        }
    )
    bad = policy.decide(_case())
    assert bad.rejected and bad.action == "keep" and bad.value == 2.0 and policy.rejections == 1
    client.enqueue_response(
        {"action": "final", "decision": "adjust", "value": 50.0, "evidence": []}
    )  # adjustment with no evidence
    assert policy.decide(_case()).rejected


def test_llm_adjustment_is_bounded_to_one_sd():
    client = MockLLMClient()
    client.enqueue_response({"action": "call_tool", "tool": "model_disagreement"})
    client.enqueue_response(
        {
            "action": "final",
            "decision": "adjust",
            "value": -10.0,
            "evidence": [{"call_id": "call_1_model_disagreement", "key": "without_mobility", "value": 0.5}],
        }
    )
    assert LLMAgentPolicy(client).decide(_case()).value == 1.0


def _event_data(n=600, seed=0):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "x_km": rng.uniform(0, 30, n),
            "y_km": rng.uniform(0, 30, n),
            "e_rain_total_mm": rng.uniform(0, 40, n),
            "b_pop_density": rng.lognormal(7, 1, n),
            "m_entropy_workday": rng.uniform(0.6, 1, n),
            "m_daytype_divergence": rng.uniform(0, 0.2, n),
            "m_entropy_weekend": rng.uniform(0.6, 1, n),
            "m_neighbour_sync": rng.uniform(-0.2, 0.9, n),
            "m_valid_days": rng.integers(20, 50, n).astype(float),
            "h_rain_days": 3.0,
            "h_rain_response": rng.normal(0, 0.1, n),
        },
        index=[f"u{i}" for i in range(n)],
    )
    frame.loc[frame.index[:10], "m_valid_days"] = 3.0  # a few genuinely thin units
    frame["excess_cumulative_loss"] = frame["m_entropy_workday"] * 3 + rng.normal(0, 0.5, n)
    frame["excess_drop"] = frame["excess_cumulative_loss"] / 10
    return EventData("E", frame, [c for c in frame.columns if c[:2] in ("e_", "b_", "m_", "h_")])


def test_triage_flags_are_unit_relative_and_budgeted():
    data = _event_data()
    cases, preds = build_cases(data, "excess_cumulative_loss", budget=50, kind="ridge")
    assert len(cases) == 50 and len(preds["A+M"]) == len(data.frame)
    thin = {c.unit_id for c in cases if "insufficient_evidence" in c.flags}
    assert thin <= set(data.frame.index[:10])  # only the genuinely thin units, not everyone


def test_router_and_scoring_run_end_to_end():
    data = _event_data()
    cases, _ = build_cases(data, "excess_cumulative_loss", budget=80, kind="ridge")
    observed = data.frame["excess_cumulative_loss"].to_dict()
    router = LearnedRouter().fit(cases, [observed[c.unit_id] for c in cases])
    decisions = [router.decide(c) for c in cases]
    scores = score_policy(cases, decisions, observed)
    assert scores["cases"] == 80 and 0 <= scores["adjust_share"] <= 1 and scores["abstain_share"] == 0
