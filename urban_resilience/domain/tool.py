"""Domain tool definitions: ToolSpec, ToolRecord, and ToolRegistry."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional

from urban_resilience.domain.context import AgentContext

ToolFn = Callable[[AgentContext], Dict[str, Any]]


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification of one deterministic tool exposed to an agent."""

    name: str
    description: str
    handler: ToolFn
    read_only: bool = True


@dataclass(frozen=True)
class ToolRecord:
    """Immutable record of one executed tool call and its output."""

    call_id: str
    tool_name: str
    output: Dict[str, Any]


@dataclass
class ToolRegistry:
    """Registry of available tools for an agent session."""

    _specs: Dict[str, ToolSpec] = field(default_factory=dict)

    def register(self, spec: ToolSpec) -> "ToolRegistry":
        self._specs[spec.name] = spec
        return self

    def register_fn(self, name: str, fn: ToolFn, description: str = "") -> "ToolRegistry":
        return self.register(ToolSpec(name=name, description=description or (fn.__doc__ or "").strip(), handler=fn))

    def has(self, name: str) -> bool:
        return name in self._specs

    def get(self, name: str) -> ToolSpec:
        if name not in self._specs:
            raise KeyError(f"Unknown tool: {name}")
        return self._specs[name]

    def names(self) -> List[str]:
        return list(self._specs.keys())

    def subset(self, exclude: Iterable[str] = ()) -> "ToolRegistry":
        dropped = set(exclude)
        return ToolRegistry({k: v for k, v in self._specs.items() if k not in dropped})

    def describe(self) -> Dict[str, str]:
        return {name: spec.description for name, spec in self._specs.items()}

    def execute(self, name: str, context: AgentContext, call_index: int) -> ToolRecord:
        spec = self.get(name)
        output = spec.handler(context)
        return ToolRecord(call_id=f"call_{call_index}_{name}", tool_name=name, output=dict(output))

    def lookup(self, name: str) -> Optional[ToolSpec]:
        return self._specs.get(name)
