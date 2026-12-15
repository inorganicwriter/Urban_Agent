"""Domain execution context: what an agent knows about a target unit/event."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class AgentContext:
    """Self-contained domain context passed to tools and policies.

    Independent of external file formats (CSV/NPZ/HDF5) or specific city schemas: adapters translate raw datasets
    into ``AgentContext`` before handing control to the application layer.
    """

    subject_id: str  # e.g. area_id or unit_id
    event_id: str
    evidence: Dict[str, Any] = field(default_factory=dict)
    event_context: Dict[str, Any] = field(default_factory=dict)
    memory: List[Dict[str, Any]] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def metric(self, key: str, default: float = float("nan")) -> float:
        value = self.evidence.get(key, default)
        return float(value) if value is not None else float("nan")
