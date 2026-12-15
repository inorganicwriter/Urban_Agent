"""Domain Subagent specification: a specialised child agent with its own prompt, tools, and budget."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence, Set

from urban_resilience.domain.tool import ToolRegistry


@dataclass(frozen=True)
class SubagentSpec:
    """Declarative blueprint of a subagent that a parent agent can delegate to as a tool."""

    name: str
    description: str
    system_prompt: str
    tools: ToolRegistry
    max_tool_calls: int = 4
    valid_decisions: Optional[Sequence[str]] = None
    fallback_decision: str = "unidentifiable"
    decisions_exempt_from_evidence: Set[str] = field(default_factory=lambda: {"unidentifiable"})
