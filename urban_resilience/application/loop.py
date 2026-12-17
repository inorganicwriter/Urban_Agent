"""Application-layer AgentLoop: orchestrates messages, model calls, tool auditing/execution, and stop conditions."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Dict, List, Optional, Sequence, Set

from urban_resilience.application.audit import StrictEvidenceAuditor
from urban_resilience.domain import (
    AgentContext,
    Conversation,
    FinalResponse,
    ModelPort,
    SubagentSpec,
    ToolAuditorPort,
    ToolRecord,
    ToolRegistry,
)


def _jsonable_output(output: Dict[str, Any]) -> Dict[str, Any]:
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in output.items()}


@dataclass(frozen=True)
class LoopConfig:
    """Stop conditions and validation policy for ``AgentLoop``."""

    max_tool_calls: int = 7
    max_depth: int = 2
    valid_decisions: Optional[Sequence[str]] = None
    fallback_decision: str = "unidentifiable"
    decisions_exempt_from_evidence: Set[str] = field(default_factory=lambda: {"unidentifiable"})
    unknown_decision_reason: str = "unknown_decision"
    invalid_tool_reason: str = "no_valid_final"
    budget_exhausted_reason: str = "no_valid_final"
    malformed_evidence_reason: str = "citation_mismatch"
    unparseable_reply_reason: str = "unparseable_reply"  # the model replied, but not with one JSON object


@dataclass
class LoopResult:
    """Outcome of running one ``AgentLoop`` session (including any delegated subagent sessions)."""

    decision: str
    confidence: str
    rationale: str
    rejected: bool
    rejection_reason: Optional[str]
    problems: List[str]
    tool_records: List[ToolRecord]
    conversation: Conversation
    final_response: Optional[FinalResponse] = None
    child_results: List["LoopResult"] = field(default_factory=list)

    @property
    def duplicate_tool_calls(self) -> int:
        names = [r.tool_name for r in self.tool_records]
        return len(names) - len(set(names))

    def subagent_transcripts(self) -> List[Dict[str, Any]]:
        """Transcript records of every delegated subagent session, depth first (empty without subagents)."""
        out: List[Dict[str, Any]] = []
        for child in self.child_results:
            out.append(child.conversation.to_record())
            out.extend(child.subagent_transcripts())
        return out


class AgentLoop:
    """Core orchestration loop: receive messages -> call model -> audit & run tools -> continue or terminate."""

    def __init__(
        self,
        model: ModelPort,
        tools: ToolRegistry,
        config: Optional[LoopConfig] = None,
        auditor: Optional[ToolAuditorPort] = None,
        subagents: Optional[Sequence[SubagentSpec]] = None,
        subagent_model: Optional[ModelPort] = None,
    ):
        self.model = model
        self.tools = tools
        self.config = config or LoopConfig()
        self.auditor: ToolAuditorPort = auditor or StrictEvidenceAuditor()
        self.subagents: Dict[str, SubagentSpec] = {s.name: s for s in (subagents or ())}
        self.subagent_model = subagent_model or model

    def _run_subagent(
        self,
        spec: SubagentSpec,
        context: AgentContext,
        parent_session_id: str,
        depth: int,
        call_index: int,
        task_args: Dict[str, Any],
    ) -> LoopResult:
        child_config = LoopConfig(
            max_tool_calls=spec.max_tool_calls,
            max_depth=self.config.max_depth,
            valid_decisions=spec.valid_decisions,
            fallback_decision=spec.fallback_decision,
            decisions_exempt_from_evidence=set(spec.decisions_exempt_from_evidence),
        )
        child_loop = AgentLoop(
            model=self.subagent_model,
            tools=spec.tools,
            config=child_config,
            auditor=self.auditor,
        )
        child_prompt = json.dumps(
            {
                "subagent": spec.name,
                "subject_id": context.subject_id,
                "event_id": context.event_id,
                "task": task_args,
            },
            ensure_ascii=False,
            default=float,
        )
        return child_loop.run(
            context=context,
            system_prompt=spec.system_prompt,
            initial_user_message=child_prompt,
            parent_session_id=parent_session_id,
            depth=depth + 1,
            session_id=f"{parent_session_id}/{spec.name}#{call_index}",
        )

    def run(
        self,
        context: AgentContext,
        system_prompt: str,
        initial_user_message: str,
        parent_session_id: Optional[str] = None,
        depth: int = 0,
        session_id: Optional[str] = None,
    ) -> LoopResult:
        resolved_id = session_id or f"{context.event_id}:{context.subject_id}"
        conv = Conversation(session_id=resolved_id, parent_session_id=parent_session_id, depth=depth)
        conv.append("system", system_prompt)
        conv.append("user", initial_user_message)
        history: List[ToolRecord] = []
        children: List[LoopResult] = []

        for _ in range(self.config.max_tool_calls + 1):
            step = self.model.next_step(conv, context)
            conv.append("assistant", json.dumps(step.raw, ensure_ascii=False, default=float))

            if step.kind == "call_tool" and step.tool_request is not None:
                tool_name = step.tool_request.tool_name
                is_subagent = tool_name in self.subagents
                if not self.tools.has(tool_name) and not is_subagent:
                    return self._reject(
                        conv, history, children, self.config.invalid_tool_reason, [f"unknown tool {tool_name!r}"]
                    )
                blocked = self.auditor.allow_tool(tool_name, history, self.config.max_tool_calls)
                if blocked is not None:
                    return self._reject(conv, history, children, self.config.budget_exhausted_reason, [blocked])
                if is_subagent:
                    if depth >= self.config.max_depth:
                        return self._reject(
                            conv,
                            history,
                            children,
                            "max_subagent_depth",
                            [f"subagent {tool_name!r} blocked at depth {depth} >= max_depth {self.config.max_depth}"],
                        )
                    child_res = self._run_subagent(
                        self.subagents[tool_name],
                        context,
                        conv.session_id,
                        depth,
                        len(history) + 1,
                        step.tool_request.arguments,
                    )
                    children.append(child_res)
                    record = ToolRecord(
                        call_id=f"call_{len(history) + 1}_{tool_name}",
                        tool_name=tool_name,
                        output={
                            "subagent": tool_name,
                            "session_id": child_res.conversation.session_id,
                            "decision": child_res.decision,
                            "confidence": child_res.confidence,
                            "rejected": child_res.rejected,
                            "rationale": child_res.rationale,
                            "tools_called": [r.tool_name for r in child_res.tool_records],
                        },
                    )
                else:
                    record = self.tools.execute(tool_name, context, call_index=len(history) + 1)
                history.append(record)
                payload = {"call_id": record.call_id, "output": _jsonable_output(record.output)}
                conv.append("user", json.dumps(payload, ensure_ascii=False, default=float))
                continue

            if step.kind == "final" and step.final_response is not None:
                return self._validate_final(conv, history, children, step.final_response)

            if step.error == "malformed evidence field":
                return self._reject(conv, history, children, self.config.malformed_evidence_reason, [step.error])
            if step.error and step.error.startswith("final missing string field"):
                return self._reject(conv, history, children, self.config.unknown_decision_reason, [step.error])
            if step.error and step.error.startswith("unparseable reply"):
                return self._reject(conv, history, children, self.config.unparseable_reply_reason, [step.error])
            return self._reject(conv, history, children, "no_valid_final", [step.error or "invalid agent step"])

        return self._reject(conv, history, children, "no_valid_final", ["max turns exceeded without final response"])

    def _validate_final(
        self,
        conv: Conversation,
        history: List[ToolRecord],
        children: List[LoopResult],
        final: FinalResponse,
    ) -> LoopResult:
        valid = self.config.valid_decisions
        if valid is not None and final.decision not in valid:
            return self._reject(
                conv,
                history,
                children,
                self.config.unknown_decision_reason,
                [f"unknown decision {final.decision!r}"],
                final_response=final,
            )
        problems = self.auditor.verify_citations(final.citations, history)
        if problems:
            return self._reject(
                conv, history, children, "citation_mismatch", problems, final_response=final
            )
        needs_evidence = final.decision not in self.config.decisions_exempt_from_evidence
        if needs_evidence and not final.citations:
            return self._reject(
                conv,
                history,
                children,
                "missing_evidence",
                ["missing required evidence citations"],
                final_response=final,
            )

        conv.finished = True
        conv.outcome = final
        return LoopResult(
            decision=final.decision,
            confidence=final.confidence,
            rationale=final.rationale,
            rejected=False,
            rejection_reason=None,
            problems=[],
            tool_records=history,
            conversation=conv,
            final_response=final,
            child_results=children,
        )

    def _reject(
        self,
        conv: Conversation,
        history: List[ToolRecord],
        children: List[LoopResult],
        reason: str,
        problems: List[str],
        final_response: Optional[FinalResponse] = None,
    ) -> LoopResult:
        conv.finished = True
        conv.rejected = True
        conv.rejection_reason = reason
        return LoopResult(
            decision=self.config.fallback_decision,
            confidence="low",
            rationale=f"rejected ({reason}): {'; '.join(problems)}",
            rejected=True,
            rejection_reason=reason,
            problems=problems,
            tool_records=history,
            conversation=conv,
            final_response=final_response,
            child_results=children,
        )
