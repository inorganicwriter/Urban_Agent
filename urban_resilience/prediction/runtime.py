"""Runtime integration between trained summary predictors and physics-based curves."""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from urban_resilience.prediction.features import FeatureAssembler
from urban_resilience.prediction.predictor import CityPredictionResult, ResiliencePredictor
from urban_resilience.types import (
    AgentEvidence,
    EventContext,
    PredictionProvenance,
    ResiliencePrediction,
    UrbanContext,
)

logger = logging.getLogger(__name__)


def physics_predictor_status(model_status: str = "untrained_fallback", **updates: Any) -> Dict[str, Any]:
    status: Dict[str, Any] = {
        "model_status": model_status,
        "engine": "monte_carlo_physics",
        "summary_metric_source": "monte_carlo_physics",
        "curve_source": "monte_carlo_physics",
        "curve_metric_source": "monte_carlo_physics",
        "external_temporal_metric_source": "monte_carlo_physics",
        "metric_sources": {
            "maximum_activity_loss": "monte_carlo_physics",
            "recovery_time_hours": "monte_carlo_physics",
            "cumulative_activity_loss": "monte_carlo_physics",
            "peak_loss_hour": "monte_carlo_physics",
            "resilience_triangle_area": "monte_carlo_physics",
        },
        "interval_source": "monte_carlo_quantile",
        "summary_interval_source": "monte_carlo_quantile",
        "curve_interval_source": "monte_carlo_quantile",
        "training_label_source": "none",
        "engineering_only": True,
        "training_event_ids": [],
        "predictor_role": "engineering_baseline",
        "accuracy_claim": "unverified_on_real_data",
    }
    status.update(updates)
    return status


class PredictorRuntime:
    """Loads an optional summary predictor and preserves metric-level provenance."""

    def __init__(
        self,
        urban_context: UrbanContext,
        output_dir: Path,
        model_artifact_path: Optional[Union[str, Path]] = None,
    ):
        self.urban_context = urban_context
        self.output_dir = Path(output_dir)
        self.model_artifact_path = Path(model_artifact_path) if model_artifact_path else None

    def _discover_model(self) -> Optional[Path]:
        if self.model_artifact_path is not None and self.model_artifact_path.exists():
            return self.model_artifact_path
        for candidate in [
            self.output_dir / "models" / "resilience_predictor.joblib",
            self.output_dir / "models" / "resilience_predictor.pt",
        ]:
            if candidate.exists():
                return candidate
        return None

    def evaluate(
        self,
        evidences: Dict[str, AgentEvidence],
        event_context: EventContext,
    ) -> Tuple[Dict[str, Any], Optional[CityPredictionResult]]:
        model_file = self._discover_model()
        if model_file is None:
            return physics_predictor_status(), None

        artifact_hash = hashlib.sha256(model_file.read_bytes()).hexdigest()
        try:
            predictor = ResiliencePredictor.load(model_file)
        except Exception as exc:
            logger.warning(
                "Model artifact at %s failed validation (%s); falling back to physics simulation.", model_file, exc
            )
            return physics_predictor_status(
                artifact_hash=artifact_hash,
                error=f"Invalid model artifact: {exc}",
            ), None

        schema_version = getattr(predictor, "feature_schema_version", "1.0.0")
        if predictor.model_version != "1.0.0" or schema_version != "1.0.0":
            return physics_predictor_status(
                artifact_hash=artifact_hash,
                error=(f"Incompatible model_version '{predictor.model_version}' or schema_version '{schema_version}'"),
            ), None

        training_meta = getattr(predictor, "training_metadata", {}) or {}
        training_city = training_meta.get("city_name")
        current_city = self.urban_context.city_name
        if (training_city and training_city != current_city) or (current_city != "Shenzhen" and not training_city):
            return physics_predictor_status(
                artifact_hash=artifact_hash,
                training_metadata=training_meta,
                training_label_source=training_meta.get("label_source", "unknown"),
                engineering_only=bool(training_meta.get("engineering_only", True)),
                error=(
                    f"Model artifact city '{training_city or 'legacy_untagged'}' "
                    f"is incompatible with '{current_city}'; using physics fallback."
                ),
            ), None
        if current_city == "Beijing":
            return physics_predictor_status(
                artifact_hash=artifact_hash,
                training_metadata=training_meta,
                training_label_source=training_meta.get("label_source", "unknown"),
                engineering_only=bool(training_meta.get("engineering_only", True)),
                error=(
                    "Beijing uses one internally consistent Monte Carlo curve; summary-only predictors are disabled "
                    "until a curve-consistent model with audited real-event labels is available."
                ),
            ), None
        common = {
            "model_version": predictor.model_version,
            "feature_schema_version": schema_version,
            "artifact_hash": artifact_hash,
            "training_metadata": training_meta,
            "training_label_source": training_meta.get("label_source", "unknown"),
            "engineering_only": bool(training_meta.get("engineering_only", False)),
            "training_event_ids": list(training_meta.get("training_event_ids", [])),
        }
        try:
            features = FeatureAssembler(self.urban_context).assemble_zone_features(
                evidences,
                hazard_intensity=event_context.zone_intensity_map,
                strict=True,
            )
        except Exception as exc:
            logger.warning("Feature assembly failed under strict mode: %s; falling back.", exc)
            return physics_predictor_status("insufficient_features", **common, error=str(exc)), None

        calibrator = getattr(predictor, "calibrator", None)
        result = predictor.predict_structured(features, calibrator=calibrator)
        has_calibrator = calibrator is not None and bool(getattr(calibrator, "nonconformity_quantiles", None))
        interval_source = "conformal" if has_calibrator else "uncalibrated"
        status = {
            "model_status": "trained_model",
            "engine": "hist_gradient_boosting",
            "summary_metric_source": "trained_model",
            "curve_source": "monte_carlo_physics",
            "curve_metric_source": "monte_carlo_physics",
            "external_temporal_metric_source": "monte_carlo_physics",
            "metric_sources": {
                "maximum_activity_loss": "trained_model",
                "recovery_time_hours": "trained_model",
                "cumulative_activity_loss": "trained_model",
                "peak_loss_hour": "monte_carlo_physics",
                "resilience_triangle_area": "monte_carlo_physics",
            },
            "interval_source": interval_source,
            "summary_interval_source": interval_source,
            "curve_interval_source": "monte_carlo_quantile",
            "model_type": predictor.model_type,
            "model_path": str(model_file),
            "calibrator": "conformal_quantile" if has_calibrator else "uncalibrated",
            "city_max_loss": float(result.city_max_loss),
            "city_recovery_time_hours": float(result.city_recovery_time_hours),
            "city_cumulative_loss": float(result.city_cumulative_loss),
            "predictor_role": "engineering_baseline",
            "accuracy_claim": "unverified_on_real_data",
            **common,
        }
        return status, result

    @staticmethod
    def apply_provenance(
        prediction: ResiliencePrediction,
        status: Dict[str, Any],
        result: Optional[CityPredictionResult],
    ) -> None:
        if status.get("model_status") == "trained_model" and result is not None:
            prediction.disruption_metrics.maximum_activity_loss = float(result.city_max_loss)
            prediction.disruption_metrics.recovery_time_hours = float(result.city_recovery_time_hours)
            prediction.disruption_metrics.cumulative_activity_loss = float(result.city_cumulative_loss)
            notes = [
                "summary metrics from trained predictor; curve from monte_carlo_physics",
                "resilience_triangle_area maintains curve integration value",
            ]
        else:
            error = status.get("error")
            notes = [error] if error else ["Default physics-based Monte Carlo baseline; no trained ML weights"]

        prediction.provenance = PredictionProvenance(
            summary_metric_source=status["summary_metric_source"],
            curve_source="monte_carlo_physics",
            curve_metric_source="monte_carlo_physics",
            external_temporal_metric_source="monte_carlo_physics",
            metric_sources=dict(status["metric_sources"]),
            model_status=status.get("model_status", "untrained_fallback"),
            model_version=status.get("model_version"),
            feature_schema_version=status.get("feature_schema_version"),
            artifact_hash=status.get("artifact_hash"),
            training_label_source=status.get("training_label_source", "none"),
            engineering_only=bool(status.get("engineering_only", True)),
            training_event_ids=list(status.get("training_event_ids", [])),
            interval_source=status.get("summary_interval_source", "monte_carlo_quantile"),
            summary_interval_source=status.get("summary_interval_source", "monte_carlo_quantile"),
            curve_interval_source="monte_carlo_quantile",
            notes=notes,
        )
