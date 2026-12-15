"""Application-layer resumable parallel batch runner backed by ``SessionStorePort``."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import threading
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

from urban_resilience.domain import Conversation, SessionStorePort


class BatchRunner:
    """Runs per-item worker functions in parallel threads with thread-local policies and resumable persistence.

    Zero direct filesystem or JSONL dependencies: all reads and writes go through ``SessionStorePort``.
    """

    def __init__(self, store: SessionStorePort, workers: int = 8):
        self.store = store
        self.workers = max(1, workers)

    def run_events(
        self,
        event_ids: Sequence[str],
        make_worker: Callable[[], Any],
        items_for_event: Callable[[str, Dict[tuple, Dict[str, Any]]], Iterable[Tuple[str, Any]]],
        execute_item: Callable[
            [Any, str, Any],
            Tuple[Dict[str, Any], Optional[Conversation], Optional[Dict[str, Any]]],
        ],
    ) -> Dict[tuple, Dict[str, Any]]:
        """Executes ``event_ids`` in order, skipping items already recorded without error.

        ``items_for_event(event_id, records)`` yields ``(subject_id, item)`` pairs.
        ``execute_item(worker, event_id, item)`` returns ``(record_dict, optional_conversation, optional_trace_dict)``.
        """
        records = self.store.load_records()
        local = threading.local()
        mem_lock = threading.Lock()

        def _run_one(entry: Tuple[str, str, Any]) -> Dict[str, Any]:
            event_id, subject_id, item = entry
            if not hasattr(local, "worker"):
                local.worker = make_worker()
            rec, conv, trace = execute_item(local.worker, event_id, item)
            if trace is not None and hasattr(self.store, "append_record_with_trace"):
                self.store.append_record_with_trace(rec, trace)
            else:
                self.store.append_record(rec, conv)
            with mem_lock:
                records[(event_id, subject_id)] = rec
            return rec

        with ThreadPoolExecutor(max_workers=self.workers) as pool:
            for event_id in event_ids:
                todo: List[Tuple[str, str, Any]] = [
                    (event_id, subject_id, item)
                    for subject_id, item in items_for_event(event_id, records)
                    if records.get((event_id, subject_id), {}).get("error", "missing") is not None
                ]
                list(pool.map(_run_one, todo))
        return records
