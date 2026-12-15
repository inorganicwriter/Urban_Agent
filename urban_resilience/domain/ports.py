"""Domain ports (abstract boundaries implemented by the adapter layer)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Protocol, Sequence, runtime_checkable

from urban_resilience.domain.context import AgentContext
from urban_resilience.domain.conversation import AgentStep, Conversation, EvidenceCitation
from urban_resilience.domain.tool import ToolRecord


@runtime_checkable
class ModelPort(Protocol):
    """Port translating an internal Conversation into a model request and parsing the reply into an AgentStep."""

    def next_step(self, conversation: Conversation, context: AgentContext) -> AgentStep:
        """Invokes the underlying model and returns the next structured AgentStep."""
        ...


@runtime_checkable
class SessionStorePort(Protocol):
    """Port translating completed conversations/records to and from external storage (files, DB, etc.)."""

    def load_records(self) -> Dict[tuple, Dict[str, Any]]:
        """Loads previously saved records keyed by (event_id, subject_id)."""
        ...

    def append_record(self, record: Dict[str, Any], conversation: Optional[Conversation] = None) -> None:
        """Persists one finished session record and optionally its conversation transcript."""
        ...


@runtime_checkable
class ToolAuditorPort(Protocol):
    """Port auditing tool calls and verifying evidence citations against recorded tool outputs."""

    def allow_tool(self, tool_name: str, history: Sequence[ToolRecord], max_calls: int) -> Optional[str]:
        """Returns None if the tool call is permitted, or an error string explaining why it is blocked."""
        ...

    def verify_citations(self, citations: Sequence[EvidenceCitation], history: Sequence[ToolRecord]) -> List[str]:
        """Returns a list of citation mismatch problems (empty list means all citations are verified)."""
        ...
