"""JSONL session store adapter: translates internal records/conversations to and from append-only JSONL files."""

from __future__ import annotations

import json
from pathlib import Path
import re
import threading
from typing import Any, Dict, Optional

from urban_resilience.domain import Conversation

_SECRET = re.compile(r"(sk-[A-Za-z0-9_\-]{6,}|\*{3,}[A-Za-z0-9]{2,})")


def redact_secrets(text: str) -> str:
    """Strips provider API keys or masked key echoes before writing anything to disk."""
    return _SECRET.sub("[redacted]", text)


class JsonlSessionStore:
    """Thread-safe append-only JSONL implementation of ``SessionStorePort``."""

    def __init__(self, out_path: Path | str, subject_key: str = "subject_id"):
        self.out_path = Path(out_path)
        self.trace_path = self.out_path.with_name(self.out_path.stem + ".transcripts.jsonl")
        self.subject_key = subject_key
        self._lock = threading.Lock()

    def load_records(self) -> Dict[tuple, Dict[str, Any]]:
        records: Dict[tuple, Dict[str, Any]] = {}
        if self.out_path.is_file():
            for line in self.out_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    records[(rec["event_id"], rec[self.subject_key])] = rec
        return records

    def append_record_with_trace(self, record: Dict[str, Any], trace: Optional[Dict[str, Any]] = None) -> None:
        """Persists one record and an optional custom trace dict (used for backward-compatible trace schemas)."""
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        line = redact_secrets(json.dumps(record, default=float, ensure_ascii=False))
        with self._lock:
            with self.out_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            if trace is not None:
                trace_line = redact_secrets(json.dumps(trace, default=float, ensure_ascii=False))
                with self.trace_path.open("a", encoding="utf-8") as fh:
                    fh.write(trace_line + "\n")

    def append_record(
        self,
        record: Dict[str, Any],
        conversation: Optional[Conversation] = None,
        child_conversations: Optional[list[Conversation]] = None,
    ) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        line = redact_secrets(json.dumps(record, default=float, ensure_ascii=False))
        with self._lock:
            with self.out_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            if conversation is not None:
                all_convs = [conversation, *(child_conversations or ())]
                with self.trace_path.open("a", encoding="utf-8") as fh:
                    for conv in all_convs:
                        trace = {
                            "session_id": conv.session_id,
                            "parent_session_id": conv.parent_session_id,
                            "depth": conv.depth,
                            "messages": [{"role": m.role, "content": m.content} for m in conv.messages],
                        }
                        fh.write(redact_secrets(json.dumps(trace, default=float, ensure_ascii=False)) + "\n")
