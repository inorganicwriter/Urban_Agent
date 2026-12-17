"""JSONL session store adapter: translates internal records/conversations to and from append-only JSONL files."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
import re
import threading
from typing import Any, Dict, Iterable, Iterator, List, Optional

from urban_resilience.domain import Conversation

logger = logging.getLogger(__name__)

_SECRET = re.compile(r"(sk-[A-Za-z0-9_\-]{6,}|\*{3,}[A-Za-z0-9]{2,})")


def redact_secrets(text: str) -> str:
    """Strips provider API keys or masked key echoes before writing anything to disk."""
    return _SECRET.sub("[redacted]", text)


def iter_jsonl(path: Path | str, skipped: Optional[List[int]] = None) -> Iterator[Dict[str, Any]]:
    """JSON objects of a JSON-lines file, skipping lines that do not parse (e.g. one torn by an interrupted write).

    Line numbers of skipped lines are appended to ``skipped`` when given. A skipped run record is simply missing, so a
    resumable run computes it again.
    """
    path = Path(path)
    if not path.is_file():
        return
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError:
            item = None
        if not isinstance(item, dict):
            logger.warning("%s: skipping unreadable line %d", path, number)
            if skipped is not None:
                skipped.append(number)
            continue
        yield item


def append_lines(path: Path, lines: Iterable[str]) -> None:
    """Appends whole lines. If an interrupted write left the file without a final newline, the torn fragment is closed
    first, so a new record never fuses with it into one unreadable line. Callers serialise access (one lock)."""
    payload = "".join(f"{line}\n" for line in lines).encode("utf-8")
    with path.open("ab+") as fh:
        if fh.seek(0, os.SEEK_END) > 0:
            fh.seek(-1, os.SEEK_END)
            if fh.read(1) != b"\n":
                fh.write(b"\n")
        fh.write(payload)


class JsonlSessionStore:
    """Thread-safe append-only JSONL implementation of ``SessionStorePort``."""

    def __init__(self, out_path: Path | str, subject_key: str = "subject_id"):
        self.out_path = Path(out_path)
        self.trace_path = self.out_path.with_name(self.out_path.stem + ".transcripts.jsonl")
        self.subject_key = subject_key
        self._lock = threading.Lock()
        self.skipped_lines: List[int] = []  # unreadable lines met by the last ``load_records``

    def load_records(self) -> Dict[tuple, Dict[str, Any]]:
        records: Dict[tuple, Dict[str, Any]] = {}
        self.skipped_lines = []
        for rec in iter_jsonl(self.out_path, self.skipped_lines):
            if "event_id" not in rec or self.subject_key not in rec:
                continue
            records[(rec["event_id"], rec[self.subject_key])] = rec
        return records

    def append_record_with_trace(self, record: Dict[str, Any], trace: Optional[Dict[str, Any]] = None) -> None:
        """Persists one record and an optional custom trace dict (used for backward-compatible trace schemas)."""
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        line = redact_secrets(json.dumps(record, default=float, ensure_ascii=False))
        with self._lock:
            append_lines(self.out_path, [line])
            if trace is not None:
                append_lines(self.trace_path, [redact_secrets(json.dumps(trace, default=float, ensure_ascii=False))])

    def append_record(
        self,
        record: Dict[str, Any],
        conversation: Optional[Conversation] = None,
        child_conversations: Optional[list[Conversation]] = None,
    ) -> None:
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        line = redact_secrets(json.dumps(record, default=float, ensure_ascii=False))
        with self._lock:
            append_lines(self.out_path, [line])
            if conversation is not None:
                traces = []
                for conv in [conversation, *(child_conversations or ())]:
                    traces.append(redact_secrets(json.dumps(conv.to_record(), default=float, ensure_ascii=False)))
                append_lines(self.trace_path, traces)
