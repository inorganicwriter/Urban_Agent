"""Tests for asynchronous simulation submission and status retrieval via FastAPI TestClient."""

import time
from fastapi.testclient import TestClient
import pytest

from urban_resilience.api import app


@pytest.fixture
def client():
    return TestClient(app)


def test_async_simulation_submit_and_poll(client: TestClient):
    payload = {
        "city_name": "Shenzhen",
        "hazard_type": "rainstorm",
        "orchestration_mode": "deterministic",
        "event_start_hour": 12,
        "duration_hours": 6,
        "total_hours": 24,
        "peak_intensity": 0.5,
        "monte_carlo_samples": 5,
    }

    # Submit simulation asynchronously
    resp = client.post("/api/v1/resilience/submit", json=payload)
    assert resp.status_code == 202
    data = resp.json()
    assert "run_id" in data
    assert data["status"] in ("pending", "running", "success")
    run_id = data["run_id"]

    # Poll status until done (with timeout)
    max_wait_seconds = 20.0
    start = time.time()
    final_status = None

    while time.time() - start < max_wait_seconds:
        poll_resp = client.get(f"/api/v1/resilience/runs/{run_id}")
        assert poll_resp.status_code == 200
        poll_data = poll_resp.json()
        final_status = poll_data.get("status")
        if final_status in ("success", "failed"):
            break
        time.sleep(0.5)

    assert final_status == "success"
    assert "disruption_metrics" in poll_data
    assert "spatial_rankings" in poll_data


def test_sqlite_registry_is_shared_and_persistent(tmp_path):
    from urban_resilience.api_runtime import SQLiteRunRegistry

    path = tmp_path / "shared_registry.sqlite3"
    first = SQLiteRunRegistry(db_path=path)
    second = SQLiteRunRegistry(db_path=path)
    first.set("run_shared", {"run_id": "run_shared", "status": "success", "value": 42})

    assert second.get("run_shared")["value"] == 42
    restarted = SQLiteRunRegistry(db_path=path)
    assert restarted.get("run_shared")["status"] == "success"
    assert restarted.latest()["run_id"] == "run_shared"


def test_async_executor_rejects_work_beyond_bounded_capacity():
    from threading import Event
    from urban_resilience.api_runtime import BoundedAsyncExecutor

    executor = BoundedAsyncExecutor(max_workers=1, queue_size=1)
    started = Event()
    release = Event()

    def blocking_task():
        started.set()
        release.wait(timeout=5)
        return "done"

    first = executor.submit(blocking_task)
    assert started.wait(timeout=2)
    second = executor.submit(blocking_task)
    assert executor.submit(blocking_task) is None

    release.set()
    assert first.result(timeout=5) == "done"
    assert second.result(timeout=5) == "done"
    executor.shutdown()
