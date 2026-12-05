"""FastAPI service for synthetic urban-resilience scenario analysis."""

from __future__ import annotations

from collections import deque
import hmac
import logging
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional
import uuid

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, model_validator

from urban_resilience import __version__
from urban_resilience.api_runtime import (
    BoundedAsyncExecutor,
    BoundedRunRegistry,
    SQLiteRunRegistry,
    build_simulation_response,
)
from urban_resilience.config import ProjectPaths, SimulationConfig
from urban_resilience.data.city_registry import canonical_city_name
from urban_resilience.data.spatial_loader import UrbanSpatialDataLoader
from urban_resilience.llm.client import LLMClient, get_llm_client
from urban_resilience.orchestration import OrchestrationError
from urban_resilience.pipeline import UrbanResiliencePipeline
from urban_resilience.types import HazardType

logger = logging.getLogger("UrbanResilienceAPI")

__all__ = ["BoundedRunRegistry", "app", "reset_api_state", "set_injected_llm_client"]

app = FastAPI(
    title="Urban Resilience Anticipatory Multi-Agent API",
    version=__version__,
    description="Beijing research pipeline and Shenzhen synthetic test scenarios; not an emergency decision system.",
)

_spatial_loader = UrbanSpatialDataLoader(city_name="Beijing")
_urban_context = _spatial_loader.load_context()


class InMemoryRateLimiter:
    """Thread-safe per-process sliding-window rate limiter."""

    def __init__(self, default_limit: int = 60):
        self.default_limit = default_limit
        self._history: Dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def get_limit(self) -> int:
        value = os.environ.get("URBAN_RATE_LIMIT_PER_MINUTE")
        if value:
            try:
                return max(1, int(value))
            except ValueError:
                pass
        return self.default_limit

    def check(self, client_id: str) -> tuple[bool, int]:
        limit = self.get_limit()
        now = time.time()
        with self._lock:
            history = self._history.setdefault(client_id, deque())
            while history and history[0] <= now - 60.0:
                history.popleft()
            if len(self._history) > 1000:
                inactive = [key for key, queue in self._history.items() if not queue]
                for key in inactive:
                    del self._history[key]
            if len(history) >= limit:
                retry_after = max(1, math.ceil(60.0 - (now - history[0])))
                return False, retry_after
            history.append(now)
            return True, 0

    def reset(self) -> None:
        with self._lock:
            self._history.clear()


_api_lock = threading.Lock()
_runs_registry = SQLiteRunRegistry()
_rate_limiter = InMemoryRateLimiter()
_async_executor = BoundedAsyncExecutor()
_injected_llm_client: Optional[LLMClient] = None


def reset_api_state(max_entries: Optional[int] = None, ttl_seconds: Optional[float] = None) -> None:
    """Resets registry, executor, limiter, and injected clients, primarily for isolated tests."""
    global _runs_registry, _async_executor, _injected_llm_client
    with _api_lock:
        _async_executor.shutdown()
        _async_executor = BoundedAsyncExecutor()
        _runs_registry = SQLiteRunRegistry(max_entries=max_entries, ttl_seconds=ttl_seconds)
        _runs_registry.clear()
        _rate_limiter.reset()
        _injected_llm_client = None


def set_injected_llm_client(client: Optional[LLMClient]) -> None:
    global _injected_llm_client
    _injected_llm_client = client


def resolve_llm_client_for_run(orchestration_mode: str) -> Optional[LLMClient]:
    if orchestration_mode != "llm_hybrid":
        return None
    if _injected_llm_client is not None:
        return _injected_llm_client
    mode_env = os.environ.get("URBAN_LLM_MODE", "").strip().lower()
    if mode_env in ("mock", "test"):
        return get_llm_client(mode="mock")
    if not os.environ.get("URBAN_LLM_API_KEY", "").strip():
        raise HTTPException(
            status_code=422,
            detail="URBAN_LLM_API_KEY environment variable is required when orchestration_mode is 'llm_hybrid'.",
        )
    return get_llm_client(mode="env")


@app.middleware("http")
async def security_and_rate_limit_middleware(request: Request, call_next):
    client_ip = request.client.host if request.client else "127.0.0.1"
    allowed, retry_after = _rate_limiter.check(client_ip)
    if not allowed:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"detail": f"Rate limit exceeded. Try again in {retry_after} seconds."},
            headers={"Retry-After": str(retry_after)},
        )

    configured_key = os.environ.get("URBAN_API_KEY", "").strip()
    if configured_key and request.url.path.startswith("/api/v1/resilience/"):
        client_key = request.headers.get("x-api-key")
        if not client_key or not hmac.compare_digest(client_key.encode("utf-8"), configured_key.encode("utf-8")):
            return JSONResponse(
                status_code=status.HTTP_401_UNAUTHORIZED,
                content={"detail": "Invalid or missing API key. Provide a valid 'X-API-Key' header."},
            )
    return await call_next(request)


class SimulationRequest(BaseModel):
    city_name: str = Field(default="Beijing", description="Target city: Beijing or Shenzhen")
    hazard_type: HazardType = Field(default=HazardType.RAIN_STORM, description="Hazard scenario type")
    event_start_hour: int = Field(default=48, ge=1, le=168, description="Hour when the hazard lands")
    duration_hours: int = Field(default=18, ge=1, le=72, description="Disturbance duration in hours")
    peak_intensity: float = Field(default=0.85, ge=0.1, le=1.0, description="Severity factor in [0.1, 1.0]")
    total_hours: int = Field(default=120, ge=24, le=168, description="Total simulation window")
    monte_carlo_samples: int = Field(default=100, ge=1, le=500, description="Monte Carlo draws")
    orchestration_mode: str = Field(default="deterministic", description="deterministic or llm_hybrid")

    @model_validator(mode="after")
    def validate_simulation_window_and_city(self) -> SimulationRequest:
        self.city_name = canonical_city_name(self.city_name)
        if self.orchestration_mode not in ("deterministic", "llm_hybrid"):
            raise ValueError("orchestration_mode must be 'deterministic' or 'llm_hybrid'")
        if self.city_name == "Beijing" and self.event_start_hour < 24:
            raise ValueError("Beijing requires at least 24 pre-event hours (event_start_hour >= 24).")
        if self.event_start_hour + self.duration_hours > self.total_hours:
            raise ValueError("event_start_hour + duration_hours exceeds total_hours")
        return self


class ZoneResponse(BaseModel):
    zone_id: str
    name: str
    latitude: float
    longitude: float
    area_sqkm: float
    population: float
    elevation_m: float
    road_density: float
    poi_counts: Dict[str, int]
    drainage_capacity: Optional[float] = None


@app.get("/health", tags=["System"])
def health_check():
    configured_key = os.environ.get("URBAN_API_KEY", "").strip()
    return {
        "status": "healthy",
        "service": "Urban Resilience Multi-Agent Anticipatory System",
        "version": __version__,
        "ready": True,
        "auth_mode": "authenticated" if configured_key else "development_open",
        "rate_limit_per_minute": _rate_limiter.get_limit(),
        "registry_entries": len(_runs_registry),
        "registry_backend": "sqlite",
        "async_workers": _async_executor.max_workers,
        "async_queue_size": _async_executor.queue_size,
    }


@app.get("/api/v1/city/zones", response_model=List[ZoneResponse], tags=["Urban Context"])
def get_urban_zones():
    return [
        ZoneResponse(
            zone_id=zone_id,
            name=zone.name,
            latitude=zone.latitude,
            longitude=zone.longitude,
            area_sqkm=zone.area_sqkm,
            population=zone.population,
            elevation_m=zone.elevation_m,
            road_density=zone.road_density_km_per_sqkm,
            poi_counts=zone.poi_counts,
            drainage_capacity=zone.drainage_capacity,
        )
        for zone_id, zone in _urban_context.zones.items()
    ]


def _simulation_config(request: SimulationRequest) -> SimulationConfig:
    return SimulationConfig(
        total_hours=request.total_hours,
        event_start_hour=request.event_start_hour,
        event_duration_hours=request.duration_hours,
        peak_intensity=request.peak_intensity,
        monte_carlo_samples=request.monte_carlo_samples,
    )


def _execute_pipeline(run_id: str, run_dir: Path, request: SimulationRequest) -> Dict[str, Any]:
    pipeline = UrbanResiliencePipeline(
        city_name=request.city_name,
        sim_config=_simulation_config(request),
        output_dir=run_dir,
        orchestration_mode=request.orchestration_mode,
        llm_client=resolve_llm_client_for_run(request.orchestration_mode),
    )
    return pipeline.run_full_pipeline(
        hazard_type=request.hazard_type,
        event_start_hour=request.event_start_hour,
        duration_hours=request.duration_hours,
        peak_intensity=request.peak_intensity,
        output_manifest_path=run_dir / "manifest.json",
    )


def _run_directory(run_id: str) -> Path:
    run_dir = ProjectPaths.OUTPUTS_DIR / "api_runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


@app.post("/api/v1/resilience/simulate", tags=["Resilience Simulation"])
def run_simulation(request: SimulationRequest):
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    run_dir = _run_directory(run_id)
    try:
        results = _execute_pipeline(run_id, run_dir, request)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except OrchestrationError as exc:
        logger.error("Simulation failed due to orchestration error: %s", exc)
        detail = str(exc)
        missing = getattr(exc, "missing_domains", None)
        if missing:
            detail = f"{detail} (missing domains: {missing})"
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail) from exc

    response = build_simulation_response(run_id, run_dir, request, results)
    _runs_registry.set(run_id, response)
    return response


def _execute_async_simulation(run_id: str, run_dir: Path, request: SimulationRequest) -> None:
    try:
        _runs_registry.set(
            run_id,
            {
                "run_id": run_id,
                "status": "running",
                "city": request.city_name,
                "hazard_type": request.hazard_type.value,
                "orchestration_mode": request.orchestration_mode,
            },
        )
        results = _execute_pipeline(run_id, run_dir, request)
        _runs_registry.set(run_id, build_simulation_response(run_id, run_dir, request, results))
    except Exception as exc:
        logger.error("Async simulation run '%s' failed: %s", run_id, exc, exc_info=True)
        _runs_registry.set(
            run_id,
            {
                "run_id": run_id,
                "status": "failed",
                "city": request.city_name,
                "hazard_type": request.hazard_type.value,
                "orchestration_mode": request.orchestration_mode,
                "error": str(exc),
            },
        )


@app.post("/api/v1/resilience/submit", status_code=status.HTTP_202_ACCEPTED, tags=["Resilience Simulation"])
def submit_simulation_async(request: SimulationRequest):
    resolve_llm_client_for_run(request.orchestration_mode)
    run_id = f"run_{uuid.uuid4().hex[:12]}"
    run_dir = _run_directory(run_id)
    _runs_registry.set(
        run_id,
        {
            "run_id": run_id,
            "status": "pending",
            "city": request.city_name,
            "hazard_type": request.hazard_type.value,
            "orchestration_mode": request.orchestration_mode,
        },
    )
    future = _async_executor.submit(_execute_async_simulation, run_id, run_dir, request)
    if future is None:
        detail = "Asynchronous simulation queue is full; retry later."
        _runs_registry.set(
            run_id,
            {
                "run_id": run_id,
                "status": "failed",
                "city": request.city_name,
                "hazard_type": request.hazard_type.value,
                "error": detail,
            },
        )
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)
    return {
        "run_id": run_id,
        "status": "pending",
        "status_url": f"/api/v1/resilience/runs/{run_id}",
        "message": "Simulation task submitted successfully and executing asynchronously.",
    }


@app.get("/api/v1/resilience/runs/{run_id}", tags=["Resilience Simulation"])
def get_simulation_run(run_id: str):
    record = _runs_registry.get(run_id)
    if record is None:
        raise HTTPException(status_code=404, detail=f"Simulation run '{run_id}' not found.")
    return record


_PLOT_FILENAMES = {
    "curve": "predicted_disruption_recovery.png",
    "map": "spatial_resilience_outlook.png",
    "dashboard": "urban_resilience_dashboard.png",
}


@app.get("/api/v1/resilience/runs/{run_id}/plots/{plot_type}", tags=["Visualizations"])
def get_run_plot_image(run_id: str, plot_type: str):
    if plot_type not in _PLOT_FILENAMES or not run_id.startswith("run_") or not run_id[4:].isalnum():
        raise HTTPException(status_code=404, detail="Invalid run ID or plot type.")
    file_path = ProjectPaths.OUTPUTS_DIR / "api_runs" / run_id / "plots" / _PLOT_FILENAMES[plot_type]
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Plot '{plot_type}' for run '{run_id}' not found.")
    return FileResponse(file_path, media_type="image/png")


@app.get("/api/v1/resilience/plots/{plot_type}", tags=["Visualizations"], deprecated=True)
def get_plot_image(plot_type: str):
    if plot_type not in _PLOT_FILENAMES:
        raise HTTPException(status_code=404, detail=f"Invalid plot type '{plot_type}'.")
    latest = _runs_registry.latest()
    if latest and latest.get("status") == "success":
        candidate = ProjectPaths.OUTPUTS_DIR / "api_runs" / latest["run_id"] / "plots" / _PLOT_FILENAMES[plot_type]
        if candidate.is_file():
            return FileResponse(candidate, media_type="image/png")
    file_path = ProjectPaths.PLOTS_DIR / _PLOT_FILENAMES[plot_type]
    if not file_path.is_file():
        raise HTTPException(status_code=404, detail=f"Plot '{plot_type}' has not been generated yet.")
    return FileResponse(file_path, media_type="image/png")
