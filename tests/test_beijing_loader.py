"""Tests for Beijing registration, streaming, quality gates, and model-city isolation."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from urban_resilience.config import SimulationConfig
from urban_resilience.data.beijing_loader import BeijingMobilityLoader, BeijingSpatialDataLoader
from urban_resilience.pipeline import UrbanResiliencePipeline
from urban_resilience.prediction.features import CANONICAL_FEATURE_COLUMNS, TARGET_COLUMNS
from urban_resilience.prediction.predictor import ResiliencePredictor
from urban_resilience.prediction.runtime import PredictorRuntime


def _write_hdf(path: Path, group: str, columns: list[str], rows: int = 96, interval_minutes: int = 15) -> None:
    start = pd.Timestamp("2024-03-24T05:00:00").value
    with h5py.File(path, "w") as handle:
        frame = handle.create_group(group)
        frame.create_dataset("axis0", data=np.array(columns, dtype="S13"))
        frame.create_dataset("axis1", data=start + np.arange(rows) * interval_minutes * 60_000_000_000)
        frame.create_dataset("block0_items", data=np.array(columns, dtype="S13"))
        frame.create_dataset("block0_values", data=np.ones((rows, len(columns))))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def beijing_fixture(tmp_path: Path) -> Path:
    coordinates = tmp_path / "coordinates.txt"
    coordinates.write_text(
        "geoid_500\tlongitude\tlatitude\na\t116.42\t39.93\nb\t116.42\t39.93\nc\t116.36\t39.91\nd\t116.36\t39.91\n",
        encoding="utf-8",
    )
    inflow = tmp_path / "inflow.h5"
    od = tmp_path / "od.h5"
    _write_hdf(inflow, "df", ["a", "b", "c", "d"])
    _write_hdf(od, "t", ["a|c", "missing|c"])
    registry = {
        "dataset_id": "BJ-TEST",
        "data_kind": "observed",
        "provenance_status": "unverified",
        "license": "test-only",
        "timestamp_timezone": "Asia/Shanghai",
        "activity_unit": "interval_count",
        "spatial_mapping": "nearest_district_centroid_approximation",
        "selection_bias": [],
        "files": {
            "inflow": {"path": inflow.name, "sha256": _sha256(inflow), "hdf_group": "df"},
            "od": {"path": od.name, "sha256": _sha256(od), "hdf_group": "t", "pairs_missing_coordinates": 1},
            "coordinates": {"path": coordinates.name},
        },
        "quality_gate": {"minimum_active_grid_ratio": 0.95, "excluded_intervals": []},
        "analysis_window": {"start_datetime": "2024-03-24T05:00:00+08:00"},
    }
    path = tmp_path / "beijing_registry.json"
    path.write_text(json.dumps(registry), encoding="utf-8")
    return path


def test_beijing_streaming_aggregation_and_forecast_causality(beijing_fixture: Path):
    context = BeijingSpatialDataLoader(beijing_fixture).load_context()
    loader = BeijingMobilityLoader(context, beijing_fixture)
    domain, forecast = loader.build_networks(
        SimulationConfig(total_hours=28, event_start_hour=24, event_duration_hours=2, monte_carlo_samples=2)
    )

    assert domain.hourly_time_series.shape == (24, 16)
    assert forecast.hourly_time_series.shape == (28, 16)
    assert domain.hourly_time_series.iloc[0].sum() == 16.0
    assert domain.hourly_time_series.loc[0, "BJ_DONGCHENG"] == 8.0
    assert domain.hourly_time_series.loc[0, "BJ_XICHENG"] == 8.0
    assert domain.od_matrices[0].loc["BJ_DONGCHENG", "BJ_XICHENG"] == 4.0
    np.testing.assert_array_equal(
        forecast.hourly_time_series.iloc[24].to_numpy(),
        domain.hourly_time_series.iloc[0].to_numpy(),
    )
    assert domain.provenance["post_event_observations_used"] is False

    observed, od, _ = loader.load_observed_window(
        pd.Timestamp("2024-03-24T05:00:00+08:00"),
        total_hours=24,
        require_od=False,
    )
    assert observed.shape == (24, 16)
    assert od == {}


def test_beijing_loads_five_minute_files_with_their_registered_resolution(beijing_fixture: Path):
    registry_path = Path(beijing_fixture)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    for key, group, columns in (
        ("inflow", "df", ["a", "b", "c", "d"]),
        ("od", "t", ["a|c", "missing|c"]),
    ):
        path = registry_path.parent / registry["files"][key]["path"]
        _write_hdf(path, group, columns, rows=288, interval_minutes=5)
        registry["files"][key]["time_resolution_minutes"] = 5
    registry_path.write_text(json.dumps(registry), encoding="utf-8")

    context = BeijingSpatialDataLoader(beijing_fixture).load_context()
    loader = BeijingMobilityLoader(context, beijing_fixture, verify_checksums=False)
    observed, od, _ = loader.load_observed_window(
        pd.Timestamp("2024-03-24T05:00:00+08:00"),
        total_hours=24,
    )
    assert observed.iloc[0].sum() == 48.0
    assert od[0].loc["BJ_DONGCHENG", "BJ_XICHENG"] == 12.0


def test_beijing_quality_gate_rejects_low_coverage(beijing_fixture: Path):
    context = BeijingSpatialDataLoader(beijing_fixture).load_context()
    registry_path = Path(beijing_fixture)
    inflow_path = registry_path.parent / "inflow.h5"
    with h5py.File(inflow_path, "r+") as handle:
        handle["df/block0_values"][:4] = 0.0
    loader = BeijingMobilityLoader(context, beijing_fixture, verify_checksums=False)
    with pytest.raises(ValueError, match="active-grid quality gate failed"):
        loader.build_networks(
            SimulationConfig(total_hours=28, event_start_hour=24, event_duration_hours=2, monte_carlo_samples=2)
        )


def test_beijing_invalid_cells_are_excluded_and_audited(beijing_fixture: Path):
    registry_path = Path(beijing_fixture)
    registry = json.loads(registry_path.read_text(encoding="utf-8"))
    for key, group in (("inflow", "df"), ("od", "t")):
        path = registry_path.parent / registry["files"][key]["path"]
        with h5py.File(path, "r+") as handle:
            values = handle[f"{group}/block0_values"]
            values[0, 0] = -5.0
            values[1, 0] = np.nan

    registry["quality_gate"]["minimum_active_grid_ratio"] = 0.75
    registry_path.write_text(json.dumps(registry), encoding="utf-8")
    context = BeijingSpatialDataLoader(beijing_fixture).load_context()
    loader = BeijingMobilityLoader(context, beijing_fixture, verify_checksums=False)
    observed, od, _ = loader.load_observed_window(
        pd.Timestamp("2024-03-24T05:00:00+08:00"),
        total_hours=24,
    )

    assert observed.iloc[0].sum() == 14.0
    assert od[0].loc["BJ_DONGCHENG", "BJ_XICHENG"] == 2.0
    assert [entry["excluded_invalid_cell_count"] for entry in loader.quality_audit] == [2, 2]


def test_beijing_is_default_research_city():
    pipeline = UrbanResiliencePipeline()
    assert pipeline.city_name == "Beijing"
    assert pipeline.sim_config.event_start_hour == 48
    assert pipeline.sim_config.total_hours == 120


def test_shenzhen_artifact_cannot_run_against_beijing(tmp_path: Path):
    context = BeijingSpatialDataLoader().load_context()
    X = pd.DataFrame(np.ones((3, len(CANONICAL_FEATURE_COLUMNS))), columns=CANONICAL_FEATURE_COLUMNS)
    y = pd.DataFrame(
        {
            "target_maximum_activity_loss": [0.2, 0.3, 0.4],
            "target_recovery_time_hours": [10.0, 20.0, 30.0],
            "target_cumulative_activity_loss": [5.0, 10.0, 15.0],
        }
    )[TARGET_COLUMNS]
    model_path = tmp_path / "shenzhen_model.joblib"
    ResiliencePredictor(model_type="ridge").fit(X, y).save(
        model_path,
        metadata={"city_name": "Shenzhen", "label_source": "synthetic_simulator", "engineering_only": True},
    )
    runtime = PredictorRuntime(context, output_dir=tmp_path, model_artifact_path=model_path)
    status, result = runtime.evaluate({}, event_context=None)
    assert result is None
    assert status["model_status"] == "untrained_fallback"
    assert "incompatible" in status["error"]


def test_beijing_disables_summary_only_predictor_for_curve_consistency(tmp_path: Path):
    context = BeijingSpatialDataLoader().load_context()
    X = pd.DataFrame(np.ones((3, len(CANONICAL_FEATURE_COLUMNS))), columns=CANONICAL_FEATURE_COLUMNS)
    y = pd.DataFrame(
        {
            "target_maximum_activity_loss": [0.2, 0.3, 0.4],
            "target_recovery_time_hours": [10.0, 20.0, 30.0],
            "target_cumulative_activity_loss": [5.0, 10.0, 15.0],
        }
    )[TARGET_COLUMNS]
    model_path = tmp_path / "beijing_model.joblib"
    ResiliencePredictor(model_type="ridge").fit(X, y).save(
        model_path,
        metadata={"city_name": "Beijing", "label_source": "synthetic_simulator", "engineering_only": True},
    )
    status, result = PredictorRuntime(context, output_dir=tmp_path, model_artifact_path=model_path).evaluate({}, None)
    assert result is None
    assert status["model_status"] == "untrained_fallback"
    assert status["summary_metric_source"] == status["curve_metric_source"] == "monte_carlo_physics"
    assert "curve-consistent" in status["error"]
