"""Data-driven refinements applied when synthesis requests a targeted follow-up.

The former refinements were fixed numbers (+0.05 intraday flexibility, a ``1 - 0.15 * hazard`` discount on
spatial redundancy) applied regardless of what the follow-up query returned. Here a refinement is only applied
when it can be recomputed from data the pipeline already holds:

* ``spatial``: route and destination redundancy are recomputed with heavily hit neighbouring zones treated as
  impassable (road adjacency + scenario hazard intensities + pre-event OD). The zone's evidence score is scaled
  by the ratio of impaired to unimpaired redundancy, so the evidence's own calibration is preserved.
* ``flexibility``: there is no event-time data on mobilised telecommuting or shift changes, so the measured
  score is retained and the follow-up is recorded as ``no_effect``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional

import networkx as nx
import numpy as np

from urban_resilience.config import compute_spatial_redundancy_score
from urban_resilience.types import MobilityNetwork, UrbanContext

# Zones whose scenario hazard intensity exceeds this are treated as impassable for rerouting.
IMPASSABLE_HAZARD = 0.6

STATUS_REFINED = "refined"
STATUS_NO_EFFECT = "no_effect"


@dataclass
class FollowUpRefinement:
    status: str
    refined_metrics: Dict[str, float] = field(default_factory=dict)
    note: str = ""
    diagnostics: Dict[str, Any] = field(default_factory=dict)


def _road_graph(urban_context: UrbanContext) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(urban_context.zone_ids)
    for zone_id, neighbours in urban_context.road_adjacency.items():
        for neighbour in neighbours:
            graph.add_edge(zone_id, neighbour)
    return graph


def _route_redundancy(graph: nx.Graph, zone_id: str, max_degree: int, transit_redundancy: float) -> float:
    degree = graph.degree(zone_id) if zone_id in graph else 0
    betweenness = nx.betweenness_centrality(graph).get(zone_id, 0.0) if graph.number_of_nodes() > 2 else 0.0
    norm_degree = degree / max(1, max_degree)
    return float(np.clip(0.45 * norm_degree + 0.25 * betweenness + 0.30 * transit_redundancy, 0.0, 1.0))


def _destination_diversity(
    zone_id: str, zone_ids: List[str], mobility_network: Optional[MobilityNetwork], blocked: set
) -> Optional[float]:
    if mobility_network is None or not mobility_network.od_matrices:
        return None
    out_flows = np.zeros(len(zone_ids), dtype=float)
    for od in mobility_network.od_matrices.values():
        if zone_id in od.index:
            out_flows += od.loc[zone_id].reindex(zone_ids).fillna(0.0).to_numpy(dtype=float)
    mask = np.array([zid in blocked and zid != zone_id for zid in zone_ids])
    out_flows[mask] = 0.0
    total = out_flows.sum()
    if total <= 1e-6:
        return 0.0
    probs = out_flows / total
    entropy = -np.sum(probs * np.log(probs + 1e-12)) / np.log(len(zone_ids))
    return float(np.clip(entropy, 0.0, 1.0))


def refine_spatial(
    zone_id: str,
    current_score: float,
    urban_context: UrbanContext,
    hazard_intensity: Mapping[str, float],
    mobility_network: Optional[MobilityNetwork] = None,
) -> FollowUpRefinement:
    graph = _road_graph(urban_context)
    if zone_id not in graph:
        return FollowUpRefinement(STATUS_NO_EFFECT, note=f"{zone_id} absent from road adjacency; score retained.")
    blocked = {zid for zid in graph.neighbors(zone_id) if float(hazard_intensity.get(zid, 0.0)) > IMPASSABLE_HAZARD}
    if not blocked:
        return FollowUpRefinement(
            STATUS_NO_EFFECT,
            note="No road-adjacent zone exceeds the impassable hazard threshold; spatial redundancy retained.",
            diagnostics={"impaired_neighbours": []},
        )

    max_degree = max((d for _, d in graph.degree()), default=1)
    transit_count = sum(1 for line in urban_context.transit_lines if zone_id in line.get("zones", []))
    transit = float(np.clip(transit_count / 3.0, 0.0, 1.0))
    impaired_graph = graph.copy()
    impaired_graph.remove_edges_from([(zone_id, zid) for zid in blocked])

    zone_ids = list(urban_context.zone_ids)
    route_before = _route_redundancy(graph, zone_id, max_degree, transit)
    route_after = _route_redundancy(impaired_graph, zone_id, max_degree, transit)
    div_before = _destination_diversity(zone_id, zone_ids, mobility_network, set())
    div_after = _destination_diversity(zone_id, zone_ids, mobility_network, blocked)
    if div_before is None or div_after is None:
        div_before = div_after = 0.0  # OD unavailable: only the route component carries the impairment

    score_before = compute_spatial_redundancy_score(div_before, route_before)
    score_after = compute_spatial_redundancy_score(div_after, route_after)
    if score_before <= 1e-9:
        return FollowUpRefinement(STATUS_NO_EFFECT, note="Unimpaired redundancy is zero; score retained.")
    ratio = float(np.clip(score_after / score_before, 0.0, 1.0))
    refined = float(np.clip(current_score * ratio, 0.0, 1.0))
    return FollowUpRefinement(
        STATUS_REFINED if abs(refined - current_score) > 1e-9 else STATUS_NO_EFFECT,
        refined_metrics={"spatial_redundancy_score": refined},
        note=(
            f"{len(blocked)} of {graph.degree(zone_id)} road-adjacent zones exceed hazard {IMPASSABLE_HAZARD}; "
            f"redundancy scaled by {ratio:.3f}."
        ),
        diagnostics={
            "impaired_neighbours": sorted(blocked),
            "route_redundancy_before": route_before,
            "route_redundancy_after": route_after,
            "destination_diversity_before": div_before,
            "destination_diversity_after": div_after,
            "impairment_ratio": ratio,
        },
    )


def refine_follow_up(
    agent_key: str,
    zone_id: str,
    zone_features: Any,
    urban_context: Optional[UrbanContext],
    mobility_network: Optional[MobilityNetwork] = None,
) -> FollowUpRefinement:
    """Dispatches a follow-up refinement; returns ``no_effect`` whenever no data supports a change."""
    if agent_key == "spatial" and urban_context is not None:
        hazard = {zid: float(v) for zid, v in zone_features["hazard_intensity"].items()}
        return refine_spatial(
            zone_id,
            float(zone_features.loc[zone_id, "spatial_redundancy"]),
            urban_context,
            hazard,
            mobility_network,
        )
    if agent_key == "flexibility":
        return FollowUpRefinement(
            STATUS_NO_EFFECT,
            note="No event-time data on mobilised telecommuting or shift changes; measured flexibility retained.",
        )
    return FollowUpRefinement(STATUS_NO_EFFECT, note=f"No data-driven refinement defined for '{agent_key}'.")
