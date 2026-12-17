"""LLM adapter: translates between internal ``Conversation``/``AgentStep`` and external LLM JSON wire formats."""

from __future__ import annotations

from typing import Any, Dict, List

from urban_resilience.domain import (
    AgentContext,
    AgentStep,
    Conversation,
    EvidenceCitation,
    FinalResponse,
    ToolCallRequest,
)
from urban_resilience.llm.client import LLMReplyError

UNPARSEABLE_PREFIX = "unparseable reply"


class JsonLLMModelAdapter:
    """Adapts any ``LLMClient`` (``complete_json``) to the domain ``ModelPort`` protocol."""

    def __init__(self, client: Any, decision_field: str = "mechanism"):
        self.client = client
        self.decision_field = decision_field

    @staticmethod
    def to_wire_messages(conversation: Conversation) -> List[Dict[str, str]]:
        """Translates domain ``Message`` objects into OpenAI-compatible chat messages."""
        return [{"role": m.role, "content": m.content} for m in conversation.messages]

    def parse_reply(self, reply: Dict[str, Any]) -> AgentStep:
        """Translates a raw JSON dict from an LLM provider into a typed domain ``AgentStep``."""
        if not isinstance(reply, dict):
            return AgentStep(kind="invalid", raw={}, error=f"non-dict reply: {type(reply).__name__}")
        action = reply.get("action")
        if action == "call_tool":
            tool_name = reply.get("tool")
            if not isinstance(tool_name, str) or not tool_name:
                return AgentStep(kind="invalid", raw=reply, error="call_tool missing tool name")
            args = reply.get("arguments") if isinstance(reply.get("arguments"), dict) else {}
            return AgentStep(kind="call_tool", tool_request=ToolCallRequest(tool_name=tool_name, arguments=args), raw=reply)
        if action == "final":
            decision = reply.get(self.decision_field)
            if not isinstance(decision, str):
                return AgentStep(
                    kind="invalid", raw=reply, error=f"final missing string field {self.decision_field!r}"
                )
            raw_evidence = reply.get("evidence", [])
            if not isinstance(raw_evidence, list) or not all(isinstance(i, dict) for i in raw_evidence):
                return AgentStep(kind="invalid", raw=reply, error="malformed evidence field")
            citations = [
                EvidenceCitation(
                    call_id=str(item.get("call_id", "")),
                    key=str(item.get("key", "")),
                    value=item.get("value"),
                )
                for item in raw_evidence
            ]
            confidence = reply.get("confidence") if reply.get("confidence") in ("high", "medium", "low") else "low"
            extra = {
                k: v
                for k, v in reply.items()
                if k not in ("action", self.decision_field, "evidence", "rationale", "confidence")
            }
            final = FinalResponse(
                decision=decision,
                payload=extra,
                citations=citations,
                rationale=str(reply.get("rationale", "")),
                confidence=confidence,
            )
            return AgentStep(kind="final", final_response=final, raw=reply)
        return AgentStep(kind="invalid", raw=reply, error=f"unknown action {action!r}")

    def next_step(self, conversation: Conversation, context: AgentContext) -> AgentStep:
        """The model's next step. A reply without a usable JSON object is the model's failure: it comes back as an
        invalid step (``AgentLoop`` rejects it as ``unparseable_reply``), with the raw text kept for the trace.
        Transport and provider errors propagate, so that the batch runner records and retries them."""
        del context  # wire request is already encoded in conversation messages
        try:
            reply = self.client.complete_json(self.to_wire_messages(conversation))
        except LLMReplyError as exc:
            return AgentStep(
                kind="invalid",
                raw={"unparseable_reply": exc.content[:4000]},
                error=f"{UNPARSEABLE_PREFIX}: {exc}"[:500],
            )
        return self.parse_reply(reply)
