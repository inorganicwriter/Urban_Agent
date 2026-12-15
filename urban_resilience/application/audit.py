"""Application-layer tool auditing and anti-fabrication citation verification."""

from __future__ import annotations

import math
import numbers
from typing import Any, List, Optional, Sequence

from urban_resilience.domain import EvidenceCitation, ToolRecord


def _values_match(cited: Any, recorded: Any, tol: float = 1e-6) -> bool:
    """Checks whether a cited value matches a recorded tool output (NaN matches None/NaN)."""
    if isinstance(recorded, bool) or isinstance(cited, bool):
        return isinstance(recorded, bool) and isinstance(cited, bool) and cited is recorded
    if isinstance(recorded, numbers.Real):
        rec_f = float(recorded)
        if math.isnan(rec_f):
            return cited is None or (isinstance(cited, numbers.Real) and math.isnan(float(cited)))
        if isinstance(cited, numbers.Real):
            cited_f = float(cited)
            if math.isnan(cited_f):
                return False
            return abs(cited_f - rec_f) <= tol * max(1.0, abs(rec_f))
        return False
    return cited == recorded


class StrictEvidenceAuditor:
    """Audits tool invocations and verifies every cited value against recorded ``ToolRecord``s."""

    def __init__(self, numeric_tol: float = 1e-6, block_duplicates: bool = False):
        self.numeric_tol = numeric_tol
        self.block_duplicates = block_duplicates

    def allow_tool(self, tool_name: str, history: Sequence[ToolRecord], max_calls: int) -> Optional[str]:
        if len(history) >= max_calls:
            return f"tool budget exhausted ({max_calls})"
        if self.block_duplicates and any(r.tool_name == tool_name for r in history):
            return f"duplicate tool call blocked: {tool_name}"
        return None

    def verify_citations(
        self, citations: Sequence[EvidenceCitation], history: Sequence[ToolRecord]
    ) -> List[str]:
        by_id = {rec.call_id: rec.output for rec in history}
        problems: List[str] = []
        for item in citations:
            if item.call_id not in by_id:
                problems.append(f"unknown call_id {item.call_id!r}")
                continue
            output = by_id[item.call_id]
            if item.key not in output:
                problems.append(f"unknown key {item.key!r} in {item.call_id!r}")
                continue
            recorded = output[item.key]
            if not _values_match(item.value, recorded, tol=self.numeric_tol):
                problems.append(f"{item.call_id}.{item.key}: cited {item.value!r} != recorded {recorded!r}")
        return problems
