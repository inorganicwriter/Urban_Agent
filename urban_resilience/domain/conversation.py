"""Domain conversation primitives: messages, actions, turns, and session state."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional

Role = Literal["system", "user", "assistant"]


@dataclass(frozen=True)
class Message:
    """Single message in an agent conversation (independent of any LLM wire format)."""

    role: Role
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ToolCallRequest:
    """Model intent to invoke one registered tool."""

    tool_name: str
    arguments: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class EvidenceCitation:
    """Structured citation tying a claim back to an exact recorded tool output."""

    call_id: str
    key: str
    value: Any


@dataclass(frozen=True)
class FinalResponse:
    """Model intent to conclude the conversation with a structured decision."""

    decision: str
    payload: Dict[str, Any] = field(default_factory=dict)
    citations: List[EvidenceCitation] = field(default_factory=list)
    rationale: str = ""
    confidence: str = "low"


@dataclass(frozen=True)
class AgentStep:
    """Parsed model output for one turn: either a tool request, a final answer, or an invalid reply."""

    kind: Literal["call_tool", "final", "invalid"]
    tool_request: Optional[ToolCallRequest] = None
    final_response: Optional[FinalResponse] = None
    raw: Dict[str, Any] = field(default_factory=dict)
    error: Optional[str] = None


@dataclass
class Conversation:
    """In-memory conversation state owned by the application loop."""

    session_id: str
    messages: List[Message] = field(default_factory=list)
    finished: bool = False
    outcome: Optional[FinalResponse] = None
    rejected: bool = False
    rejection_reason: Optional[str] = None
    parent_session_id: Optional[str] = None
    depth: int = 0

    def append(self, role: Role, content: str, **metadata: Any) -> None:
        self.messages.append(Message(role=role, content=content, metadata=metadata))

    def to_record(self) -> Dict[str, Any]:
        """Plain-JSON transcript record (session ids, depth and the exchange), as stored next to run records."""
        return {
            "session_id": self.session_id,
            "parent_session_id": self.parent_session_id,
            "depth": self.depth,
            "rejection": self.rejection_reason,
            "messages": [{"role": m.role, "content": m.content} for m in self.messages],
        }
