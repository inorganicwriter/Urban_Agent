"""Resilience Synthesis Agent reconciling multi-agent evidence and event context."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import pandas as pd

from urban_resilience.config import (
    AgentWeightConfig,
    SimulationConfig,
    SynthesisParameters,
    compute_baseline_mean,
    compute_zone_vulnerability,
)
from urban_resilience.agents.follow_up_refinement import refine_follow_up
from urban_resilience.data.hazard_profiles import HAZARD_DYNAMIC_PARAMETERS
from urban_resilience.data.terrain import (
    FLASH_FLOOD_THRESHOLD,
    LOW_LYING_THRESHOLD,
    flash_flood_exposure,
    relative_low_terrain_index,
)
from urban_resilience.types import (
    AgentEvidence,
    DisruptionMetrics,
    EventContext,
    HazardType,
    MobilityNetwork,
    ReActTrace,
    ResiliencePrediction,
    SpatialResilienceOutlook,
    SpatialZoneResilience,
    UrbanContext,
)

logger = logging.getLogger(__name__)

WATER_HAZARDS = (HazardType.RAIN_STORM, HazardType.URBAN_FLOOD, HazardType.TYPHOON)


def terrain_follow_up_reason(row: Any) -> Optional[str]:
    """Returns a spatial follow-up reason when a strongly hit water-hazard zone has risky terrain."""
    if not bool(row.get("water_hazard", False)) or row["hazard_intensity"] <= 0.6:
        return None
    flash = row.get("flash_flood_exposure")
    low = row.get("relative_low_terrain")
    if flash is not None and np.isfinite(flash) and flash >= FLASH_FLOOD_THRESHOLD:
        return "Re-verify valley road access and isolation risk under mountain flash-flood scenario."
    if low is not None and np.isfinite(low) and low >= LOW_LYING_THRESHOLD:
        return "Re-verify alternative evacuation corridors under low-lying waterlogging scenario."
    return None


def compute_disruption_metrics(
    baseline: np.ndarray,
    predicted: np.ndarray,
    event_start_hour: int = 0,
    event_duration_hours: int = 1,
    recovery_threshold_ratio: float = 0.95,
    *,
    event_start: Optional[int] = None,
) -> DisruptionMetrics:
    """Computes quantitative disruption metrics from baseline and predicted activity time series."""
    if event_start is not None:
        event_start_hour = event_start
    baseline = np.asarray(baseline, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    total_h = min(len(baseline), len(predicted))
    base = baseline[:total_h]
    pred = predicted[:total_h]
    if event_start_hour < 0 or event_start_hour >= total_h:
        raise ValueError(f"event_start_hour must be within the activity window, got {event_start_hour}")

    activity_drop = base - pred
    event_drop = activity_drop[event_start_hour:]
    event_baseline = base[event_start_hour:]
    loss_ratio = np.maximum(0.0, event_drop / np.maximum(event_baseline, 1e-9))
    max_loss = float(np.clip(np.max(loss_ratio), 0.0, 1.0))
    peak_hour = int(event_start_hour + np.argmax(loss_ratio))
    cumulative_loss = float(np.sum(np.maximum(0.0, event_drop)))

    recovery_time = float(total_h - event_start_hour)
    for t in range(event_start_hour + event_duration_hours, total_h):
        if pred[t] >= recovery_threshold_ratio * base[t]:
            recovery_time = float(t - event_start_hour)
            break

    return DisruptionMetrics(
        maximum_activity_loss=max_loss,
        cumulative_activity_loss=cumulative_loss,
        recovery_time_hours=recovery_time,
        peak_loss_hour=peak_hour,
        resilience_triangle_area=cumulative_loss,
    )


class ResilienceSynthesisAgent:
    """Central synthesis agent integrating features, reconciling evidence, performing targeted follow-ups,

    and generating event-conditioned resilience forecasts with quantified uncertainty.
    """

    def __init__(
        self,
        urban_context: UrbanContext,
        mobility_network: MobilityNetwork,
        weight_config: Optional[AgentWeightConfig] = None,
        sim_config: Optional[SimulationConfig] = None,
        parameters: Optional[SynthesisParameters] = None,
    ):
        self.urban_context = urban_context
        self.mobility_network = mobility_network
        self.weights = weight_config or AgentWeightConfig()
        self.sim_config = sim_config or SimulationConfig()
        self.params = parameters or SynthesisParameters()
        self.traces: List[ReActTrace] = []
        self.follow_up_logs: List[Dict[str, Any]] = []

    def synthesize(
        self,
        evidences: Dict[str, AgentEvidence],
        event_context: EventContext,
        agents_pool: Optional[Dict[str, Any]] = None,
    ) -> Tuple[ResiliencePrediction, SpatialResilienceOutlook, pd.DataFrame]:
        """Integrates features, reconciles evidence, triggers targeted follow-up, and forecasts resilience."""
        logger.info("Resilience Synthesis Agent: Initiating cross-agent evidence reconciliation...")

        # Step 1: Feature Integration
        zone_features = self._integrate_features(evidences, event_context)

        # Step 2: Reconcile Evidence & Check for Targeted Follow-up
        reconciliation_notes, follow_ups_needed = self._reconcile_evidence(evidences, zone_features)

        # Step 3: Execute Targeted Follow-up Loop (if agents_pool provided)
        if follow_ups_needed and agents_pool:
            zone_features = self._execute_targeted_follow_up(follow_ups_needed, agents_pool, zone_features)

        # Step 4: Event-Conditioned Prediction with Uncertainty Quantification
        prediction = self._generate_event_conditioned_prediction(zone_features, event_context)

        # Step 5: Spatial Resilience Outlook & Priority Ranking
        spatial_outlook = self._generate_spatial_outlook(zone_features, event_context, prediction)

        return prediction, spatial_outlook, zone_features

    def _integrate_features(self, evidences: Dict[str, AgentEvidence], event_context: EventContext) -> pd.DataFrame:
        """Assembles zone-level composite feature matrix."""
        rows = []
        w = self.weights.as_dict()
        low_terrain = relative_low_terrain_index(self.urban_context.zones)
        water_hazard = event_context.hazard_type in WATER_HAZARDS

        for zid in self.urban_context.zone_ids:
            zone = self.urban_context.zones[zid]

            temp_m = evidences["temporal"].zone_metrics.get(zid, {}) if "temporal" in evidences else {}
            flex_m = evidences["flexibility"].zone_metrics.get(zid, {}) if "flexibility" in evidences else {}
            pred_m = evidences["predictability"].zone_metrics.get(zid, {}) if "predictability" in evidences else {}
            spat_m = evidences["spatial"].zone_metrics.get(zid, {}) if "spatial" in evidences else {}
            func_m = evidences["functional"].zone_metrics.get(zid, {}) if "functional" in evidences else {}

            temp_score = temp_m.get("temporal_redundancy_score", 0.5)
            flex_score = flex_m.get("intraday_flexibility_score", 0.5)
            pred_score = pred_m.get("predictability_score", 0.5)
            spat_score = spat_m.get("spatial_redundancy_score", 0.5)
            func_score = func_m.get("functional_mix_score", 0.5)

            evidence_confidence = 0.0
            domain_support = [
                ("temporal", temp_m, "temporal_redundancy_score", "temporal_redundancy"),
                ("flexibility", flex_m, "intraday_flexibility_score", "intraday_flexibility"),
                ("predictability", pred_m, "predictability_score", "predictability"),
                ("spatial", spat_m, "spatial_redundancy_score", "spatial_redundancy"),
                ("functional", func_m, "functional_mix_score", "functional_mix"),
            ]
            for domain, metrics, score_key, weight_key in domain_support:
                evidence = evidences.get(domain)
                value = metrics.get(score_key)
                if evidence is not None and isinstance(value, (int, float, np.number)) and np.isfinite(value):
                    evidence_confidence += w[weight_key] * float(np.clip(evidence.confidence, 0.0, 1.0))

            # Composite intrinsic resilience score (weighted linear combination)
            composite_resilience = float(
                w["temporal_redundancy"] * temp_score
                + w["intraday_flexibility"] * flex_score
                + w["predictability"] * pred_score
                + w["spatial_redundancy"] * spat_score
                + w["functional_mix"] * func_score
            )
            composite_resilience = float(np.clip(composite_resilience, 0.05, 0.95))

            # Event shock intensity for this zone
            hazard_intensity = event_context.zone_intensity_map.get(zid, 0.5)

            # Vulnerability score: higher hazard and lower resilience yields higher vulnerability (0.0 under zero hazard)
            vulnerability = compute_zone_vulnerability(
                hazard_intensity, composite_resilience, self.params.ranking_vulnerability_offset
            )

            rows.append(
                {
                    "zone_id": zid,
                    "zone_name": zone.name,
                    "temporal_redundancy": temp_score,
                    "intraday_flexibility": flex_score,
                    "predictability": pred_score,
                    "spatial_redundancy": spat_score,
                    "functional_mix": func_score,
                    "composite_resilience": composite_resilience,
                    "evidence_confidence": float(np.clip(evidence_confidence, 0.0, 1.0)),
                    "hazard_intensity": hazard_intensity,
                    "vulnerability_score": vulnerability,
                    "elevation_m": zone.elevation_m,
                    "relative_low_terrain": np.nan if low_terrain[zid] is None else low_terrain[zid],
                    "flash_flood_exposure": (
                        np.nan if flash_flood_exposure(zone) is None else flash_flood_exposure(zone)
                    ),
                    "water_hazard": water_hazard,
                    "population": zone.population,
                }
            )

        df = pd.DataFrame(rows).set_index("zone_id")
        return df

    def _reconcile_evidence(
        self, evidences: Dict[str, AgentEvidence], zone_features: pd.DataFrame
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Identifies conflicting evidence and flags zones needing targeted follow-up."""
        notes = []
        follow_ups = []

        for zid, row in zone_features.iterrows():
            # Check for conflict: High spatial redundancy but low temporal flexibility
            if row["spatial_redundancy"] > 0.65 and row["intraday_flexibility"] < 0.35:
                note = f"Zone {zid}: Conflict between high spatial routes and rigid commuting windows."
                notes.append(note)
                follow_ups.append(
                    {
                        "zone_id": zid,
                        "target_agent": "flexibility",
                        "reason": "Examine if off-peak flexibility can be mobilized through telecommuting or flexible shifts.",
                    }
                )

            # Terrain-driven flood exposure (city-relative low-lying or steep mountain terrain)
            terrain_follow_up = terrain_follow_up_reason(row)
            if terrain_follow_up is not None:
                follow_ups.append(
                    {
                        "zone_id": zid,
                        "target_agent": "spatial",
                        "reason": terrain_follow_up,
                    }
                )

        return notes, follow_ups

    def _execute_targeted_follow_up(
        self, follow_ups: List[Dict[str, Any]], agents_pool: Dict[str, Any], zone_features: pd.DataFrame
    ) -> pd.DataFrame:
        """Executes targeted follow-up queries back to domain agents to refine evidence.

        Refinements come from :mod:`urban_resilience.agents.follow_up_refinement` and are applied only when
        recomputable from data: spatial redundancy is recomputed with heavily hit neighbours treated as
        impassable; flexibility has no event-time mobilisation data, so it is recorded as ``no_effect``.
        Composite resilience and vulnerability are recalculated for refined zones.
        """
        logger.info("Executing %d targeted follow-up inquiries...", len(follow_ups))
        updated_features = zone_features.copy()
        w = self.weights.as_dict()

        for req in follow_ups:
            zid = req["zone_id"]
            agent_key = req["target_agent"]
            target_agent = agents_pool.get(agent_key)
            if target_agent and zid in updated_features.index:
                # Trigger a targeted query action on the domain agent
                thought = f"Targeted follow-up: {req['reason']} for zone {zid}"
                target_agent.execute_react_step(
                    thought=thought,
                    action_type="query_data",
                    action_input={"query_type": "zone_info", "zone_id": zid},
                )

                refinement = refine_follow_up(
                    agent_key, zid, updated_features, self.urban_context, self.mobility_network
                )
                if "spatial_redundancy_score" in refinement.refined_metrics:
                    updated_features.loc[zid, "spatial_redundancy"] = refinement.refined_metrics[
                        "spatial_redundancy_score"
                    ]

                # Recompute composite resilience and vulnerability
                r_comp = float(
                    w["temporal_redundancy"] * updated_features.loc[zid, "temporal_redundancy"]
                    + w["intraday_flexibility"] * updated_features.loc[zid, "intraday_flexibility"]
                    + w["predictability"] * updated_features.loc[zid, "predictability"]
                    + w["spatial_redundancy"] * updated_features.loc[zid, "spatial_redundancy"]
                    + w["functional_mix"] * updated_features.loc[zid, "functional_mix"]
                )
                r_comp = float(np.clip(r_comp, 0.05, 0.95))
                updated_features.loc[zid, "composite_resilience"] = r_comp
                h_int = updated_features.loc[zid, "hazard_intensity"]
                updated_features.loc[zid, "vulnerability_score"] = compute_zone_vulnerability(
                    h_int, r_comp, self.params.ranking_vulnerability_offset
                )

                self.follow_up_logs.append(
                    {
                        "zone_id": zid,
                        "agent": agent_key,
                        "prompt": req["reason"],
                        "status": refinement.status,
                        "note": refinement.note,
                        "diagnostics": refinement.diagnostics,
                    }
                )
        return updated_features

    def _generate_event_conditioned_prediction(
        self, zone_features: pd.DataFrame, event_context: EventContext
    ) -> ResiliencePrediction:
        """Generates dynamic disruption and recovery trajectories using multi-zone dynamics with uncertainty quantification."""
        total_h = min(
            self.sim_config.total_hours,
            len(self.mobility_network.hourly_time_series),
            len(event_context.hourly_forecast),
        )
        time_hours = np.arange(total_h)

        # 1. City aggregate baseline curve
        hourly_total = self.mobility_network.hourly_time_series.sum(axis=1).values[:total_h]
        # Normalize to baseline scale 1.0 using compute_baseline_mean helper
        baseline_mean = compute_baseline_mean(
            hourly_total,
            event_start_hour=event_context.event_start_hour,
            lead_time_hours=self.sim_config.event_lead_time_hours,
        )
        if baseline_mean <= 0 or not np.isfinite(baseline_mean):
            raise ValueError(f"Invalid baseline mean: {baseline_mean}. Baseline series must be positive and non-empty.")
        norm_baseline = hourly_total / baseline_mean

        # 2. Zone-level disruption and recovery simulation
        n_mc = self.sim_config.monte_carlo_samples
        rng = np.random.default_rng(self.sim_config.random_seed)

        # Store Monte Carlo trajectory draws: shape (n_mc, total_h)
        mc_trajectories = np.zeros((n_mc, total_h), dtype=float)

        event_start = event_context.event_start_hour
        event_dur = event_context.duration_hours
        event_end = min(total_h, event_start + event_dur)
        hourly_shock = event_context.hourly_forecast[:total_h]
        loss_scale, recovery_scale = HAZARD_DYNAMIC_PARAMETERS[event_context.hazard_type]
        zone_shocks = {
            zid: (
                event_context.zone_hourly_forecast[zid][:total_h]
                if event_context.zone_hourly_forecast and zid in event_context.zone_hourly_forecast
                else hourly_shock
            )
            for zid in zone_features.index
        }
        zone_peaks = {
            zid: float(np.max(shock[event_start:event_end])) if event_end > event_start else float(np.max(shock))
            for zid, shock in zone_shocks.items()
        }

        # Pre-event empirical relative volatility for heteroscedastic baseline uncertainty
        if event_start >= 48:
            prev_base = norm_baseline[: event_start - 24]
            curr_base = norm_baseline[24:event_start]
            valid_mask = prev_base > 0.05
            if np.any(valid_mask):
                rel_diffs = (curr_base[valid_mask] - prev_base[valid_mask]) / prev_base[valid_mask]
                mad_std = float(1.4826 * np.median(np.abs(rel_diffs - np.median(rel_diffs))))
                sigma_rel = float(np.clip(mad_std if mad_std > 0 else np.std(rel_diffs), 0.033, 0.18))
            else:
                sigma_rel = 0.033
        else:
            sigma_rel = 0.033

        rel_noise_draws = rng.normal(0.0, sigma_rel, size=(n_mc, total_h))
        if n_mc >= 4:
            # Zero-center across MC samples to eliminate finite-sample mean jitter while keeping spread intact
            rel_noise_draws = rel_noise_draws - np.mean(rel_noise_draws, axis=0, keepdims=True)

        # Vectorized over Monte Carlo samples, zones and hours. Draws are taken as one (n_mc, n_active, 3)
        # standard-normal block, which consumes the generator in the same order as the former per-sample,
        # per-zone loop (resilience, hazard, recovery noise), so seeded runs reproduce earlier results.
        mean_total = np.mean(hourly_total)
        inactive_weight = 0.0
        active_ids: List[str] = []
        active_weights: List[float] = []
        for zid, row in zone_features.iterrows():
            zone_weight = np.mean(self.mobility_network.hourly_time_series[zid].values[:total_h]) / mean_total
            if float(max(0.0, row["hazard_intensity"])) <= 1e-9 or zone_peaks[zid] <= 1e-9:
                inactive_weight += zone_weight
            else:
                active_ids.append(zid)
                active_weights.append(zone_weight)

        zone_losses = np.full((n_mc, total_h), inactive_weight, dtype=float)
        if active_ids:
            active = zone_features.loc[active_ids]
            raw_hazard = np.maximum(0.0, active["hazard_intensity"].to_numpy(dtype=float))
            resilience = active["composite_resilience"].to_numpy(dtype=float)
            sigma_h = np.minimum(0.05, 0.25 * raw_hazard)
            z = rng.standard_normal(size=(n_mc, len(active_ids), 3))

            # Intrinsic shock vulnerability with Monte Carlo noise scaled proportionally near zero
            prm = self.params
            r_sample = np.clip(resilience + prm.resilience_noise_sd * z[:, :, 0], 0.05, 0.98)
            h_sample = np.clip(raw_hazard + sigma_h * z[:, :, 1], 0.0, 1.0)
            # Disruption depth during event (no artificial non-zero floor)
            max_loss_ratio = np.clip(
                h_sample * (prm.trajectory_vulnerability_offset - r_sample) * loss_scale * prm.loss_scale_multiplier,
                0.0,
                prm.max_loss_cap,
            )
            # Recovery rate: higher resilience -> faster recovery
            recovery_speed = np.maximum(
                0.01,
                (prm.recovery_base_rate + prm.recovery_resilience_gain * r_sample + prm.recovery_noise_sd * z[:, :, 2])
                * recovery_scale,
            )

            peaks = np.maximum(np.array([zone_peaks[zid] for zid in active_ids]), 1e-9)
            shocks = np.vstack([zone_shocks[zid] for zid in active_ids])  # (n_active, total_h)
            z_activity = np.ones((n_mc, len(active_ids), total_h), dtype=float)
            if event_end > event_start:
                shock_fraction = shocks[:, event_start:event_end] / peaks[:, None]
                z_activity[:, :, event_start:event_end] = np.maximum(
                    0.1, 1.0 - max_loss_ratio[:, :, None] * shock_fraction[None, :, :]
                )
            if event_end < total_h:
                end_idx = max(0, event_end - 1)
                loss_at_end = max_loss_ratio * (shocks[:, end_idx] / peaks)[None, :]
                hours_post = np.arange(total_h - event_end, dtype=float)
                remaining = loss_at_end[:, :, None] * np.exp(-recovery_speed[:, :, None] * hours_post)
                z_activity[:, :, event_end:] = np.minimum(1.0, np.maximum(0.1, 1.0 - remaining))
            zone_losses += np.einsum("z,szt->st", np.array(active_weights), z_activity)

        # Aggregate trajectory with heteroscedastic uncertainty proportional to diurnal baseline scale
        baseline_factor = np.maximum(0.05, 1.0 + rel_noise_draws)
        mc_trajectories[:, :] = np.maximum(0.001, norm_baseline * zone_losses * baseline_factor)

        # Expected predicted activity and 95% uncertainty confidence intervals
        predicted_mean = np.mean(mc_trajectories, axis=0)
        raw_lower = np.percentile(mc_trajectories, 2.5, axis=0)
        raw_upper = np.percentile(mc_trajectories, 97.5, axis=0)
        lower_95 = np.minimum(predicted_mean, raw_lower)
        upper_95 = np.maximum(predicted_mean, raw_upper)

        # Quantitative disruption metrics
        metrics = compute_disruption_metrics(
            baseline=norm_baseline,
            predicted=predicted_mean,
            event_start_hour=event_start,
            event_duration_hours=event_dur,
            recovery_threshold_ratio=self.sim_config.recovery_threshold_ratio,
        )

        return ResiliencePrediction(
            time_hours=time_hours,
            baseline_activity=norm_baseline,
            predicted_activity=predicted_mean,
            lower_bound_95=lower_95,
            upper_bound_95=upper_95,
            disruption_metrics=metrics,
        )

    def _generate_spatial_outlook(
        self, zone_features: pd.DataFrame, event_context: EventContext, prediction: ResiliencePrediction
    ) -> SpatialResilienceOutlook:
        """Constructs spatial vulnerability assessment and priority intervention ranking."""
        sorted_zones = zone_features.sort_values(by="vulnerability_score", ascending=False)
        rankings = []

        vulnerable_areas = []
        priority_ranking = []

        for rank, (zid, row) in enumerate(sorted_zones.iterrows(), 1):
            vuln_score = float(row["vulnerability_score"])
            comp_res = float(row["composite_resilience"])

            # Determine primary vulnerability driver
            zone = self.urban_context.zones[zid]
            drivers = {
                "Low Spatial Routes": 1.0 - row["spatial_redundancy"],
                "Rigid Temporal Peak": 1.0 - row["temporal_redundancy"],
            }
            if zone.attribute_provenance.get("functional") != "unavailable":
                drivers["Single Land-use Dependency"] = 1.0 - row["functional_mix"]
            if event_context.hazard_type in WATER_HAZARDS:
                low = row.get("relative_low_terrain")
                flash = row.get("flash_flood_exposure")
                if low is not None and np.isfinite(low):
                    label = "Low-lying / Surge Risk" if zone.is_coastal else "Low-lying Waterlogging Exposure"
                    drivers[label] = float(low)
                if flash is not None and np.isfinite(flash):
                    drivers["Mountain Flash-flood Exposure"] = float(flash)
            elif event_context.hazard_type == HazardType.EXTREME_HEAT:
                if zone.attribute_provenance.get("functional") != "unavailable":
                    drivers["Built-environment Heat Exposure"] = float(row["hazard_intensity"])
            elif zone.attribute_provenance.get("transit") != "unavailable":
                drivers["Transit Service Dependency"] = float(row["hazard_intensity"])
            primary_driver = max(drivers.items(), key=lambda x: x[1])[0]

            key_evidence = [
                f"Resilience index: {comp_res:.2f}",
                f"Hazard exposure: {row['hazard_intensity']:.2f}",
                f"Primary vulnerability driver: {primary_driver}",
            ]

            z_res = SpatialZoneResilience(
                zone_id=zid,
                zone_name=row["zone_name"],
                vulnerability_score=vuln_score,
                vulnerability_rank=rank,
                composite_resilience_index=comp_res,
                primary_vulnerability_driver=primary_driver,
                key_evidence=key_evidence,
                confidence=float(row.get("evidence_confidence", 0.0)),
                confidence_basis="weighted_domain_data_support; heuristic, not statistical confidence",
            )
            rankings.append(z_res)
            priority_ranking.append(zid)
            if rank <= 4:
                vulnerable_areas.append(zid)

        summary = (
            f"Spatial assessment identified {len(vulnerable_areas)} top-priority vulnerable zones: "
            f"{', '.join(vulnerable_areas)}. Highest intervention priority allocated to {rankings[0].zone_name}."
        )

        return SpatialResilienceOutlook(
            zone_rankings=rankings,
            vulnerable_areas=vulnerable_areas,
            priority_ranking=priority_ranking,
            spatial_summary=summary,
            zone_features=zone_features,
        )
