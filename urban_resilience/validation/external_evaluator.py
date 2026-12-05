"""External event evaluation, benchmarks, and scientific quality gates."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from urban_resilience.config import AgentWeightConfig, SimulationConfig, compute_baseline_mean
from urban_resilience.data.city_registry import load_city_context
from urban_resilience.data.event_intelligence import EventIntelligenceAgent
from urban_resilience.data.external_loader import ObservedEventDataset
from urban_resilience.data.mobility_loader import MobilityNetworkLoader
from urban_resilience.orchestration import OrchestrationError, SupervisorAgent, TaskStatus
from urban_resilience.prediction.runtime import physics_predictor_status
from urban_resilience.types import BaselineComparison, HazardType, PredictionProvenance
from urban_resilience.validation.baselines import PROPOSED_MODEL_NAME, forecast_reference_baselines, score_forecast
from urban_resilience.validation.external_reporting import export_external_artifacts

logger = logging.getLogger(__name__)


@dataclass
class TemporalMetrics:
    rmse: float
    mae: float
    mape_pct: float
    r2_score: float
    max_activity_loss_pred: float
    max_activity_loss_obs: float
    max_activity_loss_error: float
    peak_loss_hour_pred: int
    peak_loss_hour_obs: int
    peak_loss_hour_error: int
    recovery_time_pred: float
    recovery_time_obs: float
    recovery_time_error: float
    smape_pct: float = 0.0
    recovery_time_obs_censored: bool = False
    recovery_time_pred_censored: bool = False


@dataclass
class SpatialMetrics:
    spearman_rho_loss: float
    spearman_pvalue_loss: float
    spearman_rho_impact: Optional[float] = None
    spearman_pvalue_impact: Optional[float] = None
    # Noise-adjusted: event-window loss minus the zone's median loss over pre-event placebo windows.
    spearman_rho_excess: Optional[float] = None
    spearman_pvalue_excess: Optional[float] = None
    placebo_windows: int = 0


MIN_PLACEBO_WINDOWS = 2


def event_window_loss(series: np.ndarray, window_start: int, length: int) -> float:
    """Peak hourly loss ratio over ``[window_start, window_start + length)`` against the same hours 24h earlier."""
    window = series[window_start : window_start + length]
    reference = series[window_start - 24 : window_start - 24 + length]
    loss = np.maximum(0.0, (reference - window) / np.maximum(reference, 1e-9))
    return float(np.clip(np.max(loss), 0.0, 1.0)) if loss.size else 0.0


def placebo_excess_loss(series: np.ndarray, event_start: int, length: int) -> Tuple[Optional[float], int]:
    """Event-window loss minus the median loss of same-length pre-event windows (each vs its prior day).

    Returns ``(None, n)`` when fewer than ``MIN_PLACEBO_WINDOWS`` placebo windows fit before the event.
    Only pre-event observations are used for the placebo distribution.
    """
    if event_start < 24 or length <= 0 or event_start + length > len(series):
        return None, 0
    placebos = [
        event_window_loss(series, start, length)
        for start in range(event_start - 24, 23, -24)
        if start + length <= event_start
    ]
    if len(placebos) < MIN_PLACEBO_WINDOWS:
        return None, len(placebos)
    return event_window_loss(series, event_start, length) - float(np.median(placebos)), len(placebos)


@dataclass
class UncertaintyMetrics:
    picp_95: float
    mpiw: float
    winkler_score: float
    ece: float
    nominal_coverage: float = 0.95


@dataclass
class ValidationVerdicts:
    provenance_verdict: str
    baseline_verdict: str
    uq_verdict: str
    amplitude_verdict: str
    overall_verdict: str
    reasons: List[str]
    coverage_verdict: str = "NOT_APPLICABLE"
    role_verdict: str = "NOT_APPLICABLE"
    spatial_verdict: str = "NOT_APPLICABLE"
    baseline_skill: Optional[float] = None


# Relative RMSE improvement over the best baseline required for the baseline gate. A model that ties the
# seasonal-naive forecast to the fourth decimal adds nothing measurable and must not pass.
MIN_BASELINE_SKILL = 0.02
# Two-sided significance level for the spatial rank gate (16 districts: |rho| must reach about 0.43).
SPATIAL_ALPHA = 0.10


@dataclass
class ExternalValidationReport:
    event_id: str
    city_name: str
    hazard_type: str
    data_kind: str
    role: str
    input_mode: str
    forecast_source: str
    temporal_metrics: TemporalMetrics
    spatial_metrics: SpatialMetrics
    uncertainty_metrics: UncertaintyMetrics
    baseline_comparisons: List[BaselineComparison]
    verdicts: Optional[ValidationVerdicts] = None
    model_input_mobility: str = "synthetic"
    pre_event_window_hours: Optional[int] = None
    od_source: str = "synthetic"
    leakage_guard: str = "post_event_activity_excluded"
    predictability_source: str = "synthetic"
    profile_source: str = "synthetic"
    feature_sources: Dict[str, Any] = field(default_factory=dict)
    hybrid_components: List[str] = field(default_factory=list)
    external_temporal_metric_source: str = "monte_carlo_physics"
    validation_scope: str = "diagnostic"
    hazard_coverage_complete: bool = False
    research_asset_summary: Dict[str, Any] = field(default_factory=dict)
    od_validation_summary: Dict[str, Any] = field(default_factory=dict)
    predictor_status: Dict[str, Any] = field(default_factory=physics_predictor_status)
    prediction_provenance: Dict[str, Any] = field(
        default_factory=lambda: PredictionProvenance(
            summary_metric_source="monte_carlo_physics",
            training_label_source="none",
            engineering_only=True,
        ).to_dict()
    )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ExternalEventEvaluator:
    """Evaluates OD-covered hindcasts and explicitly separated ex-ante or synthetic diagnostics."""

    def __init__(self, output_dir: Optional[Path | str] = None):
        self.output_dir = Path(output_dir) if output_dir else Path("outputs/external")

    def evaluate_event(
        self,
        dataset: ObservedEventDataset,
        dry_run: bool = False,
        allow_unverified: bool = False,
        monte_carlo_samples: int = 200,
        random_seed: int = 42,
    ) -> Tuple[ExternalValidationReport, Dict[str, Path]]:
        if dataset.meta.data_kind == "fixture" and not dry_run:
            raise ValueError(
                f"Data policy violation: Event '{dataset.meta.event_id}' has data_kind='fixture'. "
                "Evaluating fixtures requires explicit confirmation via dry_run=True (or CLI flag --dry-run). "
                "Synthetic fixtures cannot be evaluated as empirical data without this flag."
            )
        if (dataset.meta.data_kind == "synthetic" or dataset.meta.provenance_status == "unverified") and not (
            dry_run or allow_unverified
        ):
            raise ValueError(
                f"Data policy violation: Event '{dataset.meta.event_id}' has data_kind='{dataset.meta.data_kind}' "
                f"or provenance_status='{dataset.meta.provenance_status}'. "
                "Evaluating synthetic or unverified datasets requires explicit confirmation via "
                "allow_unverified=True (or CLI flag --allow-unverified / --dry-run)."
            )

        meta = dataset.meta
        event_out_dir = self.output_dir / meta.event_id
        plots_dir = event_out_dir / "plots"
        event_out_dir.mkdir(parents=True, exist_ok=True)
        plots_dir.mkdir(parents=True, exist_ok=True)
        logger.info(
            "Starting external validation for event %s (data_kind=%s, mode=%s)...",
            meta.event_id,
            meta.data_kind,
            meta.input_mode,
        )

        base_time = pd.to_datetime(meta.start_time) - pd.Timedelta(hours=meta.event_start_hour)
        sim_config = SimulationConfig(
            total_hours=meta.total_hours,
            event_lead_time_hours=min(meta.baseline_window_hours, meta.event_start_hour),
            event_start_hour=meta.event_start_hour,
            event_duration_hours=meta.duration_hours,
            peak_intensity=meta.peak_intensity,
            monte_carlo_samples=monte_carlo_samples,
            random_seed=random_seed,
            start_datetime=base_time.to_pydatetime(),
        )
        urban_context = load_city_context(meta.city_name, event_id=meta.event_id)
        verified = meta.data_kind == "observed" and meta.provenance_status == "verified"
        if verified:
            from urban_resilience.data.observed_mobility import ObservedMobilityAdapter

            adapter = ObservedMobilityAdapter(dataset=dataset, urban_context=urban_context)
            domain_mobility = adapter.build_pre_event_network()
            forecast_mobility = adapter.build_extended_network(total_hours=meta.total_hours)
            mobility_network = forecast_mobility
            model_input_mobility = adapter.model_input_mobility
            pre_event_window_hours = adapter.pre_event_window_hours
            od_source = adapter.od_source
            leakage_guard = adapter.leakage_guard
            predictability_source = adapter.predictability_source
            profile_source = adapter.profile_source
            feature_sources = adapter.feature_sources
            hybrid_components = adapter.hybrid_components
        else:
            mobility_network = MobilityNetworkLoader(urban_context, random_seed=random_seed).generate_mobility_dataset(
                total_hours=meta.total_hours,
                start_hour_of_day=sim_config.start_hour_of_day,
                start_day_of_week=sim_config.start_day_of_week,
                start_datetime=sim_config.start_datetime,
            )
            domain_mobility = mobility_network
            forecast_mobility = mobility_network
            model_input_mobility = "synthetic"
            pre_event_window_hours = None
            od_source = "synthetic"
            leakage_guard = "post_event_activity_excluded"
            predictability_source = "synthetic"
            profile_source = "synthetic"
            feature_sources = {
                name: "synthetic"
                for name in (
                    "temporal",
                    "flexibility",
                    "spatial",
                    "functional",
                    "predictability",
                    "daily_profiles",
                    "weekly_profiles",
                    "od_flows",
                )
            }
            hybrid_components = list(feature_sources)

        hazard_values = [hazard.value for hazard in HazardType]
        hazard_enum = (
            HazardType(meta.hazard_type.lower()) if meta.hazard_type.lower() in hazard_values else HazardType.RAIN_STORM
        )
        event_context = EventIntelligenceAgent(urban_context).create_event_context(
            hazard_type=hazard_enum,
            event_start_hour=meta.event_start_hour,
            duration_hours=meta.duration_hours,
            peak_intensity=meta.peak_intensity,
            total_simulation_hours=meta.total_hours,
        )
        if meta.hazard_distribution:
            for zone_id, value in meta.hazard_distribution.items():
                if zone_id in event_context.zone_intensity_map:
                    event_context.zone_intensity_map[zone_id] = value
        if dataset.zone_hourly_hazard:
            event_context.zone_hourly_forecast = dataset.zone_hourly_hazard
            event_context.hourly_forecast = np.mean(
                np.asarray(list(dataset.zone_hourly_hazard.values()), dtype=float),
                axis=0,
            )
            event_context.peak_intensity = float(np.max(event_context.hourly_forecast))
            event_context.zone_intensity_map = {
                zone_id: float(np.max(series)) for zone_id, series in dataset.zone_hourly_hazard.items()
            }
            event_context.affected_zones = [
                zone_id for zone_id, intensity in event_context.zone_intensity_map.items() if intensity > 0.35
            ]
            event_context.source = "Registered observed-hindcast zone-hour weather"
        if meta.city_name == "Beijing":
            from urban_resilience.data.beijing_research_assets import load_event_research_assets

            event_context.research_assets = load_event_research_assets(
                meta.event_id,
                start_time=meta.start_time,
                total_hours=meta.total_hours,
                event_start_hour=meta.event_start_hour,
            )

        supervisor = SupervisorAgent(
            urban_context=urban_context,
            mobility_network=domain_mobility,
            forecast_mobility_network=forecast_mobility,
            weight_config=AgentWeightConfig(),
            sim_config=sim_config,
            output_dir=self.output_dir,
        )
        prediction, spatial_outlook, _, manifest = supervisor.run(
            event_context=event_context,
            output_manifest_path=event_out_dir / "manifest.json",
            save_manifest=True,
        )
        if manifest.status == TaskStatus.FAILED:
            raise OrchestrationError(f"External evaluation aborted: {manifest.error_summary}")

        od_validation_summary: Dict[str, Any] = {}
        od_validation_frame = None
        if meta.validation_scope in ("od_mobility_hindcast", "non_event_control"):
            from urban_resilience.validation.od_metrics import evaluate_observed_od

            if dataset.event_dir is None:
                raise ValueError("Observed OD evaluation requires an event directory.")
            od_validation_summary, od_validation_frame = evaluate_observed_od(
                dataset.event_dir,
                meta,
                urban_context.zone_ids,
            )

        baseline_comps, baseline_preds = self._evaluate_baselines(
            mobility_network=mobility_network,
            meta=meta,
            observed_normalized=dataset.normalized_city_activity,
            multi_agent_pred=prediction.predicted_activity,
            urban_context=urban_context,
            event_context=event_context,
        )
        temporal_metrics = self._compute_temporal_metrics(
            observed=dataset.normalized_city_activity,
            predicted=prediction.predicted_activity,
            baseline=prediction.baseline_activity,
            eval_start_hour=meta.event_start_hour,
            duration_hours=meta.duration_hours,
            recovery_threshold=sim_config.recovery_threshold_ratio,
            observed_baseline=baseline_preds["historical"],
        )
        observed_zone_baselines = self._build_observed_zone_baselines(dataset, mobility_network)
        spatial_metrics, spatial_df = self._compute_spatial_metrics(
            spatial_outlook,
            dataset,
            meta,
            observed_zone_baselines=observed_zone_baselines,
        )
        uncertainty_metrics = self._compute_uncertainty_metrics(
            dataset.normalized_city_activity,
            prediction.lower_bound_95,
            prediction.upper_bound_95,
            meta.event_start_hour,
        )
        verdicts = self._compute_verdicts(
            meta,
            temporal_metrics,
            uncertainty_metrics,
            baseline_comps,
            od_source=od_source,
            spatial_metrics=spatial_metrics,
        )
        report = ExternalValidationReport(
            event_id=meta.event_id,
            city_name=meta.city_name,
            hazard_type=meta.hazard_type,
            data_kind=meta.data_kind,
            role=meta.role,
            input_mode=meta.input_mode,
            forecast_source=meta.forecast_source,
            temporal_metrics=temporal_metrics,
            spatial_metrics=spatial_metrics,
            uncertainty_metrics=uncertainty_metrics,
            baseline_comparisons=baseline_comps,
            verdicts=verdicts,
            model_input_mobility=model_input_mobility,
            pre_event_window_hours=pre_event_window_hours,
            od_source=od_source,
            leakage_guard=leakage_guard,
            predictability_source=predictability_source,
            profile_source=profile_source,
            feature_sources=feature_sources,
            hybrid_components=hybrid_components,
            validation_scope=meta.validation_scope,
            hazard_coverage_complete=dataset.hazard_coverage_complete,
            research_asset_summary={
                **dict(event_context.research_assets.get("summary", {})),
                "historical_osm_status": urban_context.provenance.get("historical_osm_status", "not_applicable"),
                "rainwater_district_count": len(urban_context.research_assets.get("rainwater_utilization", {})),
                "flood_risk_background_district_count": len(
                    urban_context.research_assets.get("flood_risk_background", {})
                ),
            },
            od_validation_summary=od_validation_summary,
            predictor_status=getattr(manifest, "predictor_status", {}) or physics_predictor_status(),
            prediction_provenance=prediction.provenance.to_dict(),
        )
        artifacts = export_external_artifacts(
            event_out_dir=event_out_dir,
            plots_dir=plots_dir,
            report=report,
            meta=meta,
            dataset=dataset,
            prediction=prediction,
            baseline_preds=baseline_preds,
            spatial_df=spatial_df,
            od_df=od_validation_frame,
        )
        return report, artifacts

    def _compute_temporal_metrics(
        self,
        observed: np.ndarray,
        predicted: np.ndarray,
        baseline: np.ndarray,
        eval_start_hour: int,
        duration_hours: int,
        recovery_threshold: float,
        observed_baseline: Optional[np.ndarray] = None,
    ) -> TemporalMetrics:
        y_true = observed[eval_start_hour:]
        y_pred = predicted[eval_start_hour:]
        rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
        mae = float(mean_absolute_error(y_true, y_pred))
        mape = float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-9)))) * 100.0
        smape = (
            float(np.mean(2.0 * np.abs(y_true - y_pred) / np.maximum(np.abs(y_true) + np.abs(y_pred), 1e-9))) * 100.0
        )
        obs_base = observed_baseline if observed_baseline is not None else baseline
        loss_obs = np.maximum(0.0, (obs_base - observed) / np.maximum(obs_base, 1e-9))
        loss_pred = np.maximum(0.0, (baseline - predicted) / np.maximum(baseline, 1e-9))
        max_loss_obs = float(np.clip(np.max(loss_obs[eval_start_hour:]), 0.0, 1.0))
        max_loss_pred = float(np.clip(np.max(loss_pred[eval_start_hour:]), 0.0, 1.0))
        peak_obs = int(eval_start_hour + np.argmax(loss_obs[eval_start_hour:]))
        peak_pred = int(eval_start_hour + np.argmax(loss_pred[eval_start_hour:]))
        rec_obs = self._calc_recovery_time(observed, obs_base, eval_start_hour, duration_hours, recovery_threshold)
        rec_pred = self._calc_recovery_time(predicted, baseline, eval_start_hour, duration_hours, recovery_threshold)
        return TemporalMetrics(
            rmse=rmse,
            mae=mae,
            mape_pct=mape,
            r2_score=float(r2_score(y_true, y_pred)),
            max_activity_loss_pred=max_loss_pred,
            max_activity_loss_obs=max_loss_obs,
            max_activity_loss_error=abs(max_loss_pred - max_loss_obs),
            peak_loss_hour_pred=peak_pred,
            peak_loss_hour_obs=peak_obs,
            peak_loss_hour_error=abs(peak_pred - peak_obs),
            recovery_time_pred=rec_pred,
            recovery_time_obs=rec_obs,
            recovery_time_error=abs(rec_pred - rec_obs),
            smape_pct=smape,
            recovery_time_obs_censored=self._recovery_censored(
                observed, obs_base, eval_start_hour, duration_hours, recovery_threshold
            ),
            recovery_time_pred_censored=self._recovery_censored(
                predicted, baseline, eval_start_hour, duration_hours, recovery_threshold
            ),
        )

    @staticmethod
    def _calc_recovery_time(
        activity: np.ndarray,
        baseline: np.ndarray,
        start_hour: int,
        duration_hours: int,
        threshold: float,
    ) -> float:
        total_h = min(len(activity), len(baseline))
        for hour in range(min(total_h, start_hour + duration_hours), total_h):
            if activity[hour] / max(baseline[hour], 1e-9) >= threshold:
                return float(hour - start_hour)
        return float(total_h - start_hour)

    @staticmethod
    def _recovery_censored(
        activity: np.ndarray,
        baseline: np.ndarray,
        start_hour: int,
        duration_hours: int,
        threshold: float,
    ) -> bool:
        total_h = min(len(activity), len(baseline))
        for hour in range(min(total_h, start_hour + duration_hours), total_h):
            if activity[hour] / max(baseline[hour], 1e-9) >= threshold:
                return False
        return True

    @staticmethod
    def _build_observed_zone_baselines(
        dataset: ObservedEventDataset,
        mobility_network: Optional[Any] = None,
    ) -> pd.DataFrame:
        """Builds strictly ex-ante per-zone diurnal baselines matching normalized_zone_activity."""
        meta = dataset.meta
        start = int(meta.event_start_hour)
        total_h = min(int(meta.total_hours), len(dataset.normalized_zone_activity))
        baselines = pd.DataFrame(
            index=dataset.normalized_zone_activity.index[:total_h],
            columns=sorted(dataset.target_zones),
            dtype=float,
        )
        lead_h = min(getattr(meta, "baseline_window_hours", 24), start) if start > 0 else 1
        ts_df = getattr(mobility_network, "hourly_time_series", None) if mobility_network is not None else None

        for zone_id in sorted(dataset.target_zones):
            norm_obs = dataset.normalized_zone_activity[zone_id].to_numpy(dtype=float)[:total_h]
            if start >= 24:
                zone_base = norm_obs.copy()
                cycle = 168 if start >= 168 else 24
                for hour in range(start, total_h):
                    zone_base[hour] = zone_base[hour - cycle]
                baselines[zone_id] = zone_base
            elif ts_df is not None and zone_id in ts_df.columns and start > 0:
                raw_z = ts_df[zone_id].to_numpy(dtype=float)[:total_h]
                try:
                    z_mean = compute_baseline_mean(raw_z, event_start_hour=start, lead_time_hours=lead_h)
                    baselines[zone_id] = raw_z / z_mean
                except ValueError:
                    baselines[zone_id] = np.ones(total_h, dtype=float)
            else:
                baselines[zone_id] = np.ones(total_h, dtype=float)
        return baselines

    def _compute_spatial_metrics(
        self,
        spatial_outlook: Any,
        dataset: ObservedEventDataset,
        meta: Any,
        observed_zone_baselines: Optional[pd.DataFrame] = None,
    ) -> Tuple[SpatialMetrics, pd.DataFrame]:
        zone_dict = {zone.zone_id: zone for zone in spatial_outlook.zone_rankings}
        zone_baselines = (
            observed_zone_baselines
            if observed_zone_baselines is not None
            else self._build_observed_zone_baselines(dataset, None)
        )
        records = []
        pred_vulns = []
        obs_losses = []
        obs_impacts = []
        excess_losses: List[Optional[float]] = []
        placebo_counts: List[int] = []
        has_impacts = bool(dataset.zone_impacts)
        for zone_id in sorted(dataset.target_zones):
            zone = zone_dict.get(zone_id)
            pred_vuln = zone.vulnerability_score if zone else 0.5
            activity = dataset.normalized_zone_activity[zone_id].to_numpy(dtype=float)[meta.event_start_hour :]
            if zone_id in zone_baselines.columns:
                zone_base = zone_baselines[zone_id].to_numpy(dtype=float)[meta.event_start_hour :]
                loss_series = np.maximum(0.0, (zone_base - activity) / np.maximum(zone_base, 1e-9))
            else:
                loss_series = np.maximum(0.0, 1.0 - activity)
            obs_loss = float(np.clip(np.max(loss_series), 0.0, 1.0))
            full_series = dataset.normalized_zone_activity[zone_id].to_numpy(dtype=float)
            excess, n_placebo = placebo_excess_loss(
                full_series, int(meta.event_start_hour), int(getattr(meta, "duration_hours", 0) or 0)
            )
            excess_losses.append(excess)
            placebo_counts.append(n_placebo)
            impact = dataset.zone_impacts.get(zone_id, np.nan)
            records.append(
                {
                    "zone_id": zone_id,
                    "zone_name": zone.zone_name if zone else zone_id,
                    "predicted_vulnerability": round(pred_vuln, 4),
                    "predicted_vulnerability_rank": zone.vulnerability_rank if zone else 99,
                    "observed_peak_loss": round(obs_loss, 4),
                    "observed_excess_loss": None if excess is None else round(excess, 4),
                    "observed_impact_score": round(impact, 4) if np.isfinite(impact) else None,
                }
            )
            pred_vulns.append(pred_vuln)
            obs_losses.append(obs_loss)
            if has_impacts and np.isfinite(impact):
                obs_impacts.append(impact)
        spatial_df = pd.DataFrame(records)
        spatial_df["observed_loss_rank"] = (
            spatial_df["observed_peak_loss"].rank(ascending=False, method="min").astype(int)
        )
        if len(set(obs_losses)) > 1 and len(set(pred_vulns)) > 1:
            loss_result = spearmanr(pred_vulns, obs_losses)
            rho_loss, p_loss = float(loss_result.statistic), float(loss_result.pvalue)
        else:
            rho_loss, p_loss = 0.0, 1.0
        rho_impact = p_impact = None
        if has_impacts and len(obs_impacts) == len(pred_vulns) and len(set(obs_impacts)) > 1:
            impact_result = spearmanr(pred_vulns, obs_impacts)
            rho_impact, p_impact = float(impact_result.statistic), float(impact_result.pvalue)
        rho_excess = p_excess = None
        if (
            all(value is not None for value in excess_losses)
            and len(set(excess_losses)) > 1
            and len(set(pred_vulns)) > 1
        ):
            excess_result = spearmanr(pred_vulns, excess_losses)
            rho_excess, p_excess = float(excess_result.statistic), float(excess_result.pvalue)
        metrics = SpatialMetrics(
            rho_loss,
            p_loss,
            rho_impact,
            p_impact,
            spearman_rho_excess=rho_excess,
            spearman_pvalue_excess=p_excess,
            placebo_windows=min(placebo_counts) if placebo_counts else 0,
        )
        return metrics, spatial_df

    def _compute_uncertainty_metrics(
        self,
        observed: np.ndarray,
        lower_bound: np.ndarray,
        upper_bound: np.ndarray,
        eval_start_hour: int,
    ) -> UncertaintyMetrics:
        y_true = observed[eval_start_hour:]
        lower = lower_bound[eval_start_hour:]
        upper = upper_bound[eval_start_hour:]
        picp = float(np.mean((y_true >= lower) & (y_true <= upper)))
        widths = upper - lower
        penalties = widths.copy()
        below = y_true < lower
        above = y_true > upper
        penalties[below] += 40.0 * (lower[below] - y_true[below])
        penalties[above] += 40.0 * (y_true[above] - upper[above])
        return UncertaintyMetrics(
            picp_95=picp,
            mpiw=float(np.mean(widths)),
            winkler_score=float(np.mean(penalties)),
            ece=abs(picp - 0.95),
        )

    def _evaluate_baselines(
        self,
        mobility_network: Any,
        meta: Any,
        observed_normalized: np.ndarray,
        multi_agent_pred: np.ndarray,
        urban_context: Any,
        event_context: Any,
    ) -> Tuple[List[BaselineComparison], Dict[str, np.ndarray]]:
        del urban_context, event_context
        start = meta.event_start_hour
        total_h = meta.total_hours
        y_true = observed_normalized[start:]
        raw_base = mobility_network.hourly_time_series.sum(axis=1).values[:total_h]
        base_mean = compute_baseline_mean(raw_base, start, getattr(meta, "baseline_window_hours", 24))
        norm_base = raw_base / base_mean
        forecasts = forecast_reference_baselines(observed_normalized, start, total_h, norm_base)
        agent_pred = multi_agent_pred[:total_h]
        models = list(forecasts.named().items()) + [(PROPOSED_MODEL_NAME, agent_pred)]
        comparisons = [score_forecast(name, y_true, pred[start:]) for name, pred in models]
        return comparisons, {
            "historical": forecasts.seasonal_24,
            "seasonal_168": forecasts.seasonal_long,
            "autoregressive": forecasts.ridge_ar,
            "multi_agent": agent_pred,
        }

    @staticmethod
    def _compute_verdicts(
        meta: Any,
        temporal_metrics: TemporalMetrics,
        uncertainty_metrics: UncertaintyMetrics,
        baseline_comparisons: List[BaselineComparison],
        od_source: str = "synthetic",
        spatial_metrics: Optional[Any] = None,
    ) -> ValidationVerdicts:
        reasons: List[str] = []
        core = meta.validation_scope == "od_mobility_hindcast"
        provenance = "PASS" if meta.data_kind == "observed" and meta.provenance_status == "verified" else "FAILED"
        if provenance == "FAILED":
            reasons.append(f"数据属性为 {meta.data_kind} (状态: {meta.provenance_status})，非已审计真实历史观测")
        coverage = "NOT_APPLICABLE"
        role_verdict = "NOT_APPLICABLE"
        if core:
            coverage = "PASS" if od_source == "observed_pre_event" else "FAILED"
            if coverage == "FAILED":
                reasons.append(f"核心 OD 验证不允许非观测或回退 OD 来源: {od_source}")
            role_verdict = "TEST" if meta.role == "test" else "CALIBRATION_ONLY"
            if role_verdict == "CALIBRATION_ONLY":
                reasons.append("校准事件仅用于开发与诊断，不能作为独立测试集 PASS 证据")
        elif meta.validation_scope == "non_event_control":
            role_verdict = "CONTROL"
            reasons.append("非事件参考窗口用于误报和正常节律分析，不属于灾害精度验证")
        proposed = next((item for item in baseline_comparisons if "Proposed" in item.model_name), None)
        others = [item for item in baseline_comparisons if "Proposed" not in item.model_name]
        skill: Optional[float] = None
        if proposed is None:
            baseline = "FAILED"
            reasons.append("缺少 Multi-Agent 评估结果")
        elif others and any(item.rmse < proposed.rmse for item in others):
            baseline = "FAILED"
            better = [item.model_name for item in others if item.rmse < proposed.rmse]
            reasons.append(f"Multi-Agent 预测误差 (RMSE={proposed.rmse:.4f}) 劣于基线模型: {', '.join(better)}")
        else:
            baseline = "PASS"
        if proposed is not None and others:
            best = min(others, key=lambda item: item.rmse)
            skill = 1.0 - proposed.rmse / best.rmse if best.rmse > 0 else 0.0
            if baseline == "PASS" and skill < MIN_BASELINE_SKILL:
                baseline = "FAILED"
                reasons.append(
                    f"相对最佳基线 {best.model_name} 的 RMSE 技巧分仅 {skill:.2%}，低于 {MIN_BASELINE_SKILL:.0%} 门槛，"
                    "与基线无实质差异"
                )
        # Prefer the noise-adjusted (placebo excess) correlation: raw peak loss is inflated in low-volume zones.
        spatial = "NOT_APPLICABLE"
        rho = pvalue = None
        rho_label = "实测损失"
        if spatial_metrics is not None:
            rho = getattr(spatial_metrics, "spearman_rho_excess", None)
            pvalue = getattr(spatial_metrics, "spearman_pvalue_excess", None)
            rho_label = "扣除灾前日常波动后的超额损失"
            if rho is None:
                rho = getattr(spatial_metrics, "spearman_rho_loss", None)
                pvalue = getattr(spatial_metrics, "spearman_pvalue_loss", None)
                rho_label = "实测损失"
        if rho is not None and np.isfinite(rho):
            significant = pvalue is not None and np.isfinite(pvalue) and pvalue < SPATIAL_ALPHA
            if significant and rho > 0:
                spatial = "PASS"
            elif significant:
                spatial = "FAILED"
                reasons.append(f"脆弱性排序与{rho_label}显著负相关 (Spearman ρ={rho:.3f}, p={pvalue:.3f})")
            else:
                spatial = "INCONCLUSIVE"
                reasons.append(
                    f"脆弱性排序与{rho_label}无显著关联 (Spearman ρ={rho:.3f}, p={pvalue:.3f} ≥ {SPATIAL_ALPHA})，"
                    "不能支持空间排序有效"
                )
        uq = "PASS" if uncertainty_metrics.picp_95 >= 0.80 else "FAILED"
        if uq == "FAILED":
            reasons.append(f"不确定性置信带实际覆盖率不足 (PICP={uncertainty_metrics.picp_95:.2%} < 80.00%)")
        amplitude = "PASS" if temporal_metrics.max_activity_loss_error <= 0.15 else "FAILED"
        if amplitude == "FAILED":
            reasons.append(f"最大活动损失振幅误差过大 (误差={temporal_metrics.max_activity_loss_error:.2%} > 15.00%)")
        gates = [provenance, baseline, uq, amplitude, spatial]
        if core:
            gates.append(coverage)
        if any(item in ("FAILED", "INCONCLUSIVE") for item in gates):
            overall = "FAILED"
        elif role_verdict in ("CALIBRATION_ONLY", "CONTROL"):
            overall = "DIAGNOSTIC"
        else:
            overall = "PASS"
        return ValidationVerdicts(
            provenance,
            baseline,
            uq,
            amplitude,
            overall,
            reasons,
            coverage_verdict=coverage,
            role_verdict=role_verdict,
            spatial_verdict=spatial,
            baseline_skill=skill,
        )
