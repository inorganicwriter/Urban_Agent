"""Domain layer: pure language of the agent system (conversation, tools, context, and ports).

Zero dependencies on ``application/``, ``adapters/``, network I/O, or filesystem storage.
"""

from urban_resilience.domain.context import AgentContext
from urban_resilience.domain.conversation import (
    AgentStep,
    Conversation,
    EvidenceCitation,
    FinalResponse,
    Message,
    Role,
    ToolCallRequest,
)
from urban_resilience.domain.ports import ModelPort, SessionStorePort, ToolAuditorPort
from urban_resilience.domain.subagent import SubagentSpec
from urban_resilience.domain.tool import ToolFn, ToolRecord, ToolRegistry, ToolSpec

__all__ = [
    "AgentContext",
    "AgentStep",
    "Conversation",
    "EvidenceCitation",
    "FinalResponse",
    "Message",
    "ModelPort",
    "Role",
    "SessionStorePort",
    "SubagentSpec",
    "ToolAuditorPort",
    "ToolCallRequest",
    "ToolFn",
    "ToolRecord",
    "ToolRegistry",
    "ToolSpec",
]
