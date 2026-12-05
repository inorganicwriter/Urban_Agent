"""Persistent run state, bounded execution, and shared API response construction."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import logging

from urban_resilience.config import ProjectPaths
from urban_resilience.prediction.provenance import get_provenance_warning, get_synthetic_warning
from urban_resilience.types import PredictionProvenance

logger = logging.getLogger(__name__)


def _positive_int(value: Any, default: int) -> int:
    try:
        parsed = int(value)
        return parsed if parsed >= 1 else default
    except (TypeError, ValueError):
        return default


def _positive_float(value: Any, default: float) -> float:
    try:
        parsed = float(value)
        return parsed if parsed > 0.0 and math.isfinite(parsed) else default
    except (TypeError, ValueError):
        return default


class SQLiteRunRegistry:
    """SQLite-backed run registry shared by processes and preserved across restarts."""

    def __init__(
        self,
        max_entries: Optional[int] = None,
        ttl_seconds: Optional[float] = None,
        db_path: Optional[Path | str] = None,
    ):
        raw_max = max_entries if max_entries is not None else os.environ.get("URBAN_REGISTRY_MAX_ENTRIES", 100)
        raw_ttl = ttl_seconds if ttl_seconds is not None else os.environ.get("URBAN_REGISTRY_TTL_SECONDS", 86400.0)
        self.max_entries = _positive_int(raw_max, 100)
        self.ttl_seconds = _positive_float(raw_ttl, 86400.0)
        self._db_path = Path(db_path) if db_path is not None else None

    @property
    def db_path(self) -> Path:
        if self._db_path is not None:
            return self._db_path
        configured = os.environ.get("URBAN_REGISTRY_DB_PATH")
        return Path(configured) if configured else ProjectPaths.OUTPUTS_DIR / "api_runs" / "registry.sqlite3"

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(self.db_path, timeout=30.0)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA journal_mode=WAL")
        connection.execute("PRAGMA busy_timeout=30000")
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS simulation_runs (
                run_id TEXT PRIMARY KEY,
                created_ts REAL NOT NULL,
                updated_ts REAL NOT NULL,
                payload TEXT NOT NULL
            )
            """
        )
        return connection

    @staticmethod
    def _decode(row: sqlite3.Row) -> Dict[str, Any]:
        return json.loads(row["payload"])

    def _purge_locked(self, connection: sqlite3.Connection) -> None:
        cutoff = time.time() - self.ttl_seconds
        connection.execute("DELETE FROM simulation_runs WHERE created_ts <= ?", (cutoff,))
        rows = connection.execute("SELECT run_id FROM simulation_runs ORDER BY created_ts DESC, run_id DESC").fetchall()
        overflow = [row["run_id"] for row in rows[self.max_entries :]]
        if overflow:
            connection.executemany("DELETE FROM simulation_runs WHERE run_id = ?", [(run_id,) for run_id in overflow])

    def set(self, run_id: str, record: Dict[str, Any]) -> None:
        now = time.time()
        payload = dict(record)
        payload.setdefault("created_at", datetime.now(timezone.utc).isoformat())
        serialized = json.dumps(payload, ensure_ascii=False, default=str)
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO simulation_runs (run_id, created_ts, updated_ts, payload)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET updated_ts = excluded.updated_ts, payload = excluded.payload
                """,
                (run_id, now, now, serialized),
            )
            self._purge_locked(connection)

    def get(self, run_id: str, default: Any = None) -> Any:
        with self._connect() as connection:
            row = connection.execute(
                "SELECT created_ts, payload FROM simulation_runs WHERE run_id = ?",
                (run_id,),
            ).fetchone()
            if row is None:
                return default
            if time.time() - float(row["created_ts"]) > self.ttl_seconds:
                connection.execute("DELETE FROM simulation_runs WHERE run_id = ?", (run_id,))
                return default
            return json.loads(row["payload"])

    def latest(self) -> Optional[Dict[str, Any]]:
        with self._connect() as connection:
            self._purge_locked(connection)
            row = connection.execute(
                "SELECT payload FROM simulation_runs ORDER BY created_ts DESC, run_id DESC LIMIT 1"
            ).fetchone()
            return json.loads(row["payload"]) if row is not None else None

    def clear(self) -> None:
        with self._connect() as connection:
            connection.execute("DELETE FROM simulation_runs")

    def __len__(self) -> int:
        with self._connect() as connection:
            self._purge_locked(connection)
            return int(connection.execute("SELECT COUNT(*) FROM simulation_runs").fetchone()[0])

    def __contains__(self, run_id: str) -> bool:
        return self.get(run_id) is not None

    def __getitem__(self, run_id: str) -> Dict[str, Any]:
        value = self.get(run_id)
        if value is None:
            raise KeyError(run_id)
        return value

    def __setitem__(self, run_id: str, record: Dict[str, Any]) -> None:
        self.set(run_id, record)

    def keys(self) -> List[str]:
        return [record["run_id"] for record in self.items()]

    def values(self) -> List[Dict[str, Any]]:
        return [record for _, record in self.items()]

    def items(self) -> List[tuple[str, Dict[str, Any]]]:
        with self._connect() as connection:
            self._purge_locked(connection)
            rows = connection.execute(
                "SELECT run_id, payload FROM simulation_runs ORDER BY created_ts, run_id"
            ).fetchall()
            return [(row["run_id"], json.loads(row["payload"])) for row in rows]


BoundedRunRegistry = SQLiteRunRegistry


class BoundedAsyncExecutor:
    """Thread pool with a fixed worker count and a bounded pending queue."""

    def __init__(self, max_workers: Optional[int] = None, queue_size: Optional[int] = None):
        workers = max_workers if max_workers is not None else os.environ.get("URBAN_ASYNC_WORKERS", 2)
        queue = queue_size if queue_size is not None else os.environ.get("URBAN_ASYNC_QUEUE_SIZE", 8)
        self.max_workers = _positive_int(workers, 2)
        self.queue_size = _positive_int(queue, 8)
        self._capacity = threading.BoundedSemaphore(self.max_workers + self.queue_size)
        self._executor = ThreadPoolExecutor(max_workers=self.max_workers, thread_name_prefix="urban-simulation")

    def submit(self, function: Callable[..., Any], *args: Any) -> Optional[Future[Any]]:
        if not self._capacity.acquire(blocking=False):
            return None

        def guarded() -> Any:
            try:
                return function(*args)
            finally:
                self._capacity.release()

        try:
            return self._executor.submit(guarded)
        except Exception:
            self._capacity.release()
            raise

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


def build_simulation_response(
    run_id: str,
    run_dir: Path,
    request: Any,
    results: Dict[str, Any],
) -> Dict[str, Any]:
    prediction = results["prediction"]
    outlook = results["spatial_outlook"]
    metrics = prediction.disruption_metrics
    provenance = getattr(prediction, "provenance", None) or PredictionProvenance(
        summary_metric_source="monte_carlo_physics",
        training_label_source="none",
        engineering_only=True,
    )
    rankings = [
        {
            "rank": zone.vulnerability_rank,
            "zone_id": zone.zone_id,
            "zone_name": zone.zone_name,
            "vulnerability_score": round(zone.vulnerability_score, 3),
            "composite_resilience": round(zone.composite_resilience_index, 3),
            "primary_driver": zone.primary_vulnerability_driver,
            "evidence_support": round(zone.confidence, 3),
            "confidence_basis": zone.confidence_basis,
        }
        for zone in outlook.zone_rankings
    ]
    plot_paths = results["plot_paths"]
    plot_urls = {
        plot_type: f"/api/v1/resilience/runs/{run_id}/plots/{plot_type}" for plot_type in ("curve", "map", "dashboard")
    }
    manifest = results.get("manifest")
    return {
        "run_id": run_id,
        "status": "success",
        "city": request.city_name,
        "hazard_type": request.hazard_type.value,
        "orchestration_mode": request.orchestration_mode,
        "stop_reason": getattr(manifest, "stop_reason", None),
        "input_provenance": {
            "urban_context": getattr(manifest, "metadata", {}).get("urban_context_provenance", {}),
            "mobility": getattr(manifest, "metadata", {}).get("mobility_provenance", {}),
            "forecast_mobility": getattr(manifest, "metadata", {}).get("forecast_mobility_provenance", {}),
        },
        "indicators": results["key_indicators"],
        "disruption_metrics": {
            "maximum_activity_loss": round(metrics.maximum_activity_loss, 4),
            "cumulative_activity_loss": round(metrics.cumulative_activity_loss, 2),
            "recovery_time_hours": round(metrics.recovery_time_hours, 1),
            "peak_loss_hour": metrics.peak_loss_hour,
        },
        "spatial_rankings": rankings,
        "vulnerable_areas": outlook.vulnerable_areas,
        "metric_sources": dict(provenance.metric_sources),
        "prediction_provenance": provenance.to_dict(),
        "predictor_status": getattr(manifest, "predictor_status", {}) or {},
        "predictor_role": provenance.predictor_role,
        "accuracy_claim": provenance.accuracy_claim,
        "training_label_source": provenance.training_label_source,
        "engineering_only": bool(provenance.engineering_only),
        "training_event_ids": list(provenance.training_event_ids),
        "synthetic_warning": get_synthetic_warning(provenance),
        "provenance_warning": get_provenance_warning(provenance),
        "artifacts_dir": str(run_dir),
        "manifest_path": str(run_dir / "manifest.json"),
        "timeseries_csv": str(run_dir / "disruption_recovery_timeseries.csv"),
        "spatial_rankings_csv": str(run_dir / "spatial_priority_rankings.csv"),
        "plots": plot_paths,
        "plot_urls": plot_urls,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }
