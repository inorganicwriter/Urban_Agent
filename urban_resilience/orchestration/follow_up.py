"""Follow-up controller translating cross-agent conflicts into targeted follow-up tasks."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from urban_resilience.config import AgentWeightConfig, compute_zone_vulnerability
from urban_resilience.agents.follow_up_refinement import STATUS_REFINED, refine_follow_up
from urban_resilience.agents.resilience_synthesis import terrain_follow_up_reason
from urban_resilience.orchestration.contracts import (
    FOLLOW_UP_SUCCESS_STATUSES,
    Task,
    TaskResult,
    TaskStatus,
    is_follow_up_success_status,
)
from urban_resilience.orchestration.evidence_bus import EvidenceBus
from urban_resilience.types import AgentEvidence, MobilityNetwork, UrbanContext

logger = logging.getLogger(__name__)

__all__ = [
    "FOLLOW_UP_SUCCESS_STATUSES",
    "FollowUpController",
    "is_follow_up_success_status",
]


class FollowUpController:
    """Detects evidence reconciliation conflicts, schedules targeted inquiry tasks, and applies refinements."""

    def __init__(
        self,
        weight_config: Optional[AgentWeightConfig] = None,
        urban_context: Optional[UrbanContext] = None,
        mobility_network: Optional[MobilityNetwork] = None,
    ):
        self.weights = weight_config or AgentWeightConfig()
        self.urban_context = urban_context
        self.mobility_network = mobility_network
        self.follow_up_logs: List[Dict[str, Any]] = []

    def identify_follow_ups(
        self,
        zone_features: pd.DataFrame,
    ) -> Tuple[List[str], List[Dict[str, Any]]]:
        """Scans integrated zone features for domain conflicts and vulnerability edge cases."""
        notes: List[str] = []
        follow_ups: List[Dict[str, Any]] = []

        for zid, row in zone_features.iterrows():
            # Conflict: High spatial redundancy but low intraday flexibility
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

    def create_follow_up_tasks(
        self,
        follow_ups_needed: List[Dict[str, Any]],
        dependencies: Optional[List[str]] = None,
    ) -> List[Task]:
        """Constructs explicit Task objects for each follow-up request."""
        tasks: List[Task] = []
        deps = list(dependencies or [])

        for req in follow_ups_needed:
            agent = req["target_agent"]
            zid = req["zone_id"]
            reason = req["reason"]
            tid = f"follow_up_{agent}_{zid}"

            tasks.append(
                Task(
                    task_id=tid,
                    agent_name=agent,
                    action="targeted_inquiry",
                    payload={
                        "zone_id": zid,
                        "reason": reason,
                        "thought": f"Targeted follow-up: {reason} for zone {zid}",
                        "action_type": "query_data",
                        "action_input": {"query_type": "zone_info", "zone_id": zid},
                    },
                    dependencies=deps,
                    metadata={"target_agent": agent, "zone_id": zid, "reason": reason},
                )
            )

        return tasks

    def apply_follow_up_results(
        self,
        follow_ups_needed: List[Dict[str, Any]],
        task_results: Dict[str, TaskResult],
        zone_features: pd.DataFrame,
        weights: Optional[AgentWeightConfig] = None,
        evidence_bus: Optional[EvidenceBus] = None,
    ) -> Tuple[pd.DataFrame, List[Dict[str, Any]]]:
        """Applies mathematical refinements to zone features and optionally syncs them to EvidenceBus."""
        w = (weights or self.weights).as_dict()
        updated_features = zone_features.copy()
        new_logs: List[Dict[str, Any]] = []

        for req in follow_ups_needed:
            zid = req["zone_id"]
            agent_key = req["target_agent"]
            tid = f"follow_up_{agent_key}_{zid}"
            result = task_results.get(tid)

            # Apply refinement if task succeeded or returned valid output
            if result and result.status in (TaskStatus.SUCCESS, TaskStatus.DEGRADED) and zid in updated_features.index:
                refinement = refine_follow_up(
                    agent_key, zid, updated_features, self.urban_context, self.mobility_network
                )
                refined_metric: Dict[str, float] = (
                    dict(refinement.refined_metrics) if refinement.status == STATUS_REFINED else {}
                )
                if "spatial_redundancy_score" in refined_metric:
                    updated_features.loc[zid, "spatial_redundancy"] = refined_metric["spatial_redundancy_score"]

                if evidence_bus is not None and refined_metric:
                    refined_ev = AgentEvidence(
                        agent_name=agent_key,
                        metrics=dict(refined_metric),
                        zone_metrics={zid: dict(refined_metric)},
                        traces=[],
                        confidence=float(
                            np.clip(
                                getattr(evidence_bus.get_all_evidences().get(agent_key), "confidence", 0.5), 0.0, 1.0
                            )
                        ),
                        qualitative_inference=f"Data-driven follow-up refinement for zone {zid}: {refinement.note}",
                    )
                    evidence_bus.merge_zone_evidence(agent_key, refined_ev, task_id=tid)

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
                updated_features.loc[zid, "vulnerability_score"] = compute_zone_vulnerability(h_int, r_comp)

                log_entry = {
                    "zone_id": zid,
                    "target_zone": zid,
                    "agent": agent_key,
                    "prompt": req["reason"],
                    "status": refinement.status,
                    "note": refinement.note,
                    "diagnostics": refinement.diagnostics,
                    "task_id": tid,
                }
                new_logs.append(log_entry)
                self.follow_up_logs.append(log_entry)

        return updated_features, new_logs
