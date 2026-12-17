"""Tests for the Domain / Application / Adapter layered Agent architecture and import boundaries."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any, Dict, List

from urban_resilience.adapters import (
    JsonLLMModelAdapter,
    JsonlSessionStore,
    area_case_to_context,
    unit_case_to_context,
)
from urban_resilience.application import AgentLoop, LoopConfig, StrictEvidenceAuditor
from urban_resilience.domain import (
    AgentContext,
    ModelPort,
    SessionStorePort,
    SubagentSpec,
    ToolAuditorPort,
    ToolRegistry,
)
from urban_resilience.grid.agentic import UnitCase
from urban_resilience.grid.mechanism_agent import AreaCase

PKG_ROOT = Path(__file__).resolve().parent.parent / "urban_resilience"


def _imported_modules(directory: Path) -> List[str]:
    found: List[str] = []
    for path in sorted(directory.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.append(node.module)
    return found


def test_layer_import_boundaries_are_strict():
    domain_imports = _imported_modules(PKG_ROOT / "domain")
    for mod in domain_imports:
        assert not mod.startswith(
            ("urban_resilience.application", "urban_resilience.adapters", "urban_resilience.grid", "urban_resilience.llm")
        ), f"domain layer must not import {mod}"

    app_imports = _imported_modules(PKG_ROOT / "application")
    for mod in app_imports:
        assert not mod.startswith(
            ("urban_resilience.adapters", "urban_resilience.grid", "urban_resilience.llm")
        ), f"application layer must not import {mod}"


def test_data_layers_depend_downward_only():
    """core <- data <- grid: the science types import no project package, and the data layer never imports the
    science code (it reads stored data; grid builds it)."""
    core_imports = _imported_modules(PKG_ROOT / "core")
    for mod in core_imports:
        assert not (mod.startswith("urban_resilience.") and not mod.startswith("urban_resilience.core")), (
            f"core must not import {mod}"
        )
    for mod in _imported_modules(PKG_ROOT / "data"):
        assert not mod.startswith(
            ("urban_resilience.grid", "urban_resilience.application", "urban_resilience.adapters", "urban_resilience.llm")
        ), f"data layer must not import {mod}"


class _StubLLMClient:
    def __init__(self, replies: List[Dict[str, Any]]):
        self._replies = list(replies)
        self.calls: List[List[Dict[str, str]]] = []

    def complete_json(self, messages: List[Dict[str, str]], **_: Any) -> Dict[str, Any]:
        self.calls.append(messages)
        return self._replies.pop(0)


def _demo_tools() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register_fn("loss_profile", lambda ctx: {"shock_loss": ctx.metric("shock_loss"), "ok": True})
    reg.register_fn("rain_exposure", lambda ctx: {"rain_ratio": ctx.metric("rain_ratio")})
    return reg


def test_agent_loop_verified_flow_and_persistence(tmp_path):
    client = _StubLLMClient(
        [
            {"action": "call_tool", "tool": "loss_profile"},
            {
                "action": "final",
                "mechanism": "local_exposure_loss",
                "confidence": "high",
                "evidence": [{"call_id": "call_1_loss_profile", "key": "shock_loss", "value": 0.42}],
                "rationale": "Loss clearly elevated.",
            },
        ]
    )
    model = JsonLLMModelAdapter(client, decision_field="mechanism")
    auditor = StrictEvidenceAuditor()
    store = JsonlSessionStore(tmp_path / "sessions.jsonl")
    assert isinstance(model, ModelPort)
    assert isinstance(auditor, ToolAuditorPort)
    assert isinstance(store, SessionStorePort)

    ctx = AgentContext(subject_id="A1", event_id="E1", evidence={"shock_loss": 0.42, "rain_ratio": 1.5})
    loop = AgentLoop(
        model=model,
        tools=_demo_tools(),
        config=LoopConfig(max_tool_calls=4, valid_decisions=("local_exposure_loss", "unidentifiable")),
        auditor=auditor,
    )
    res = loop.run(ctx, system_prompt="sys", initial_user_message='{"area_id":"A1"}')
    assert not res.rejected
    assert res.decision == "local_exposure_loss"
    assert res.confidence == "high"
    assert len(res.tool_records) == 1
    assert res.duplicate_tool_calls == 0

    store.append_record(
        {"event_id": "E1", "subject_id": "A1", "decision": res.decision, "note": "key sk-secret123456"},
        res.conversation,
    )
    loaded = store.load_records()
    assert loaded[("E1", "A1")]["decision"] == "local_exposure_loss"
    assert "sk-secret" not in loaded[("E1", "A1")]["note"]
    assert store.trace_path.is_file()


def test_agent_loop_rejects_fabricated_citation_and_tracks_duplicates():
    client = _StubLLMClient(
        [
            {"action": "call_tool", "tool": "loss_profile"},
            {"action": "call_tool", "tool": "loss_profile"},
            {
                "action": "final",
                "mechanism": "local_exposure_loss",
                "evidence": [{"call_id": "call_1_loss_profile", "key": "shock_loss", "value": 0.99}],
            },
        ]
    )
    ctx = AgentContext(subject_id="A1", event_id="E1", evidence={"shock_loss": 0.2})
    loop = AgentLoop(
        model=JsonLLMModelAdapter(client),
        tools=_demo_tools(),
        config=LoopConfig(max_tool_calls=4, valid_decisions=("local_exposure_loss", "unidentifiable")),
    )
    res = loop.run(ctx, "sys", "{}")
    assert res.rejected
    assert res.rejection_reason == "citation_mismatch"
    assert res.decision == "unidentifiable"
    assert res.duplicate_tool_calls == 1


def test_legacy_grid_cases_translate_to_domain_context():
    area = AreaCase("1000m_1_2", "E1", {"shock_loss": 0.3}, {"placebos": 8}, [{"event_id": "E0", "mechanism": "m"}])
    ctx = area_case_to_context(area)
    assert ctx.subject_id == "1000m_1_2" and ctx.metric("shock_loss") == 0.3 and len(ctx.memory) == 1

    unit = UnitCase("u1", 0.5, 0.2, 0.4, 0.1, {"m_log_volume": 7.0}, ["model_conflict"], 2.0)
    uctx = unit_case_to_context(unit, event_id="E1")
    assert uctx.subject_id == "u1" and uctx.metric("base_pred") == 0.5 and uctx.metadata["flags"] == ["model_conflict"]


def test_subagent_delegation_isolated_context_and_tree_persistence(tmp_path):
    # Child subagent diagnoses rainfall exposure in its own isolated conversation; parent cites child's decision.
    child_tools = ToolRegistry()
    child_tools.register_fn("rain_exposure", lambda ctx: {"rain_ratio": ctx.metric("rain_ratio")})
    rain_subagent = SubagentSpec(
        name="rain_specialist",
        description="Checks whether local rainfall explains the shock.",
        system_prompt="You are a rainfall specialist.",
        tools=child_tools,
        max_tool_calls=2,
        valid_decisions=("heavy_local_rain", "light_local_rain", "unidentifiable"),
    )

    parent_client = _StubLLMClient(
        [
            {"action": "call_tool", "tool": "rain_specialist", "arguments": {"focus": "local_vs_city"}},
            {
                "action": "final",
                "mechanism": "local_exposure_loss",
                "confidence": "high",
                "evidence": [{"call_id": "call_1_rain_specialist", "key": "decision", "value": "heavy_local_rain"}],
                "rationale": "Delegated rain specialist confirmed heavy local rain.",
            },
        ]
    )
    child_client = _StubLLMClient(
        [
            {"action": "call_tool", "tool": "rain_exposure"},
            {
                "action": "final",
                "mechanism": "heavy_local_rain",
                "confidence": "high",
                "evidence": [{"call_id": "call_1_rain_exposure", "key": "rain_ratio", "value": 1.8}],
                "rationale": "Local rain ratio 1.8 >= 1.2.",
            },
        ]
    )

    ctx = AgentContext(subject_id="A1", event_id="E1", evidence={"rain_ratio": 1.8})
    loop = AgentLoop(
        model=JsonLLMModelAdapter(parent_client, decision_field="mechanism"),
        tools=_demo_tools(),
        config=LoopConfig(max_tool_calls=4, max_depth=2, valid_decisions=("local_exposure_loss", "unidentifiable")),
        subagents=[rain_subagent],
        subagent_model=JsonLLMModelAdapter(child_client, decision_field="mechanism"),
    )
    res = loop.run(ctx, "parent sys", '{"area_id":"A1"}')
    assert not res.rejected
    assert res.decision == "local_exposure_loss"
    assert len(res.child_results) == 1
    child = res.child_results[0]
    assert not child.rejected
    assert child.decision == "heavy_local_rain"
    assert child.conversation.parent_session_id == res.conversation.session_id
    assert child.conversation.session_id == f"{res.conversation.session_id}/rain_specialist#1"
    assert child.conversation.depth == 1
    assert res.conversation.depth == 0

    store = JsonlSessionStore(tmp_path / "tree.jsonl")
    store.append_record(
        {"event_id": "E1", "subject_id": "A1", "decision": res.decision},
        res.conversation,
        child_conversations=[c.conversation for c in res.child_results],
    )
    lines = [line for line in store.trace_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert '"depth": 0' in lines[0] and '"depth": 1' in lines[1]


def test_subagent_max_depth_guard_prevents_recursion():
    sub = SubagentSpec(
        name="rain_specialist",
        description="Rain check",
        system_prompt="sys",
        tools=ToolRegistry(),
    )
    client = _StubLLMClient([{"action": "call_tool", "tool": "rain_specialist"}])
    loop = AgentLoop(
        model=JsonLLMModelAdapter(client),
        tools=ToolRegistry(),
        config=LoopConfig(max_tool_calls=3, max_depth=0),
        subagents=[sub],
    )
    res = loop.run(AgentContext(subject_id="A1", event_id="E1"), "sys", "{}")
    assert res.rejected
    assert res.rejection_reason == "max_subagent_depth"
    assert res.decision == "unidentifiable"
