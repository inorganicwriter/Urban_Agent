"""One-at-a-time sensitivity analysis of the synthesis model's heuristic parameters.

Every heuristic constant in :class:`urban_resilience.config.SynthesisParameters` and every agent weight is
perturbed by a relative step (default +-20%, weights renormalised to sum to one) while everything else is held
fixed. For each perturbation the module reports how city-level outputs move and how stable the district
vulnerability ranking is. Outputs that swing strongly under plausible perturbations should not be reported
without that caveat.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from urban_resilience.agents.resilience_synthesis import ResilienceSynthesisAgent
from urban_resilience.config import AgentWeightConfig, SimulationConfig, SynthesisParameters
from urban_resilience.types import AgentEvidence, EventContext, MobilityNetwork, UrbanContext

DEFAULT_STEPS = (-0.2, 0.2)


@dataclass
class _Outputs:
    max_loss: float
    recovery_hours: float
    cumulative_loss: float
    ranking: List[str]
    vulnerability: pd.Series


def _run(
    urban_context: UrbanContext,
    mobility_network: MobilityNetwork,
    evidences: Dict[str, AgentEvidence],
    event_context: EventContext,
    sim_config: SimulationConfig,
    weights: AgentWeightConfig,
    params: SynthesisParameters,
) -> _Outputs:
    agent = ResilienceSynthesisAgent(urban_context, mobility_network, weights, sim_config, parameters=params)
    prediction, outlook, features = agent.synthesize(evidences, event_context)
    metrics = prediction.disruption_metrics
    return _Outputs(
        metrics.maximum_activity_loss,
        metrics.recovery_time_hours,
        metrics.cumulative_activity_loss,
        list(outlook.priority_ranking),
        features["vulnerability_score"],
    )


def _perturbed_weights(base: Dict[str, float], key: str, step: float) -> AgentWeightConfig:
    raised = dict(base)
    raised[key] = base[key] * (1.0 + step)
    total = sum(raised.values())
    return AgentWeightConfig(**{name: value / total for name, value in raised.items()})


def run_sensitivity_analysis(
    urban_context: UrbanContext,
    mobility_network: MobilityNetwork,
    evidences: Dict[str, AgentEvidence],
    event_context: EventContext,
    sim_config: Optional[SimulationConfig] = None,
    weights: Optional[AgentWeightConfig] = None,
    params: Optional[SynthesisParameters] = None,
    steps: Iterable[float] = DEFAULT_STEPS,
    top_k: int = 4,
) -> pd.DataFrame:
    """Returns one row per (parameter, step) with output deltas and ranking stability versus the base run."""
    sim_config = sim_config or SimulationConfig()
    weights = weights or AgentWeightConfig()
    params = params or SynthesisParameters()
    base = _run(urban_context, mobility_network, evidences, event_context, sim_config, weights, params)
    base_top = set(base.ranking[:top_k])

    rows = []

    def record(group: str, name: str, step: float, value: float, out: _Outputs) -> None:
        aligned = out.vulnerability.reindex(base.vulnerability.index)
        rho = spearmanr(base.vulnerability, aligned).statistic if base.vulnerability.nunique() > 1 else np.nan
        rows.append(
            {
                "group": group,
                "parameter": name,
                "relative_step": step,
                "value": value,
                "max_loss": out.max_loss,
                "max_loss_delta": out.max_loss - base.max_loss,
                "recovery_hours": out.recovery_hours,
                "recovery_hours_delta": out.recovery_hours - base.recovery_hours,
                "cumulative_loss_delta_pct": (
                    100.0 * (out.cumulative_loss - base.cumulative_loss) / base.cumulative_loss
                    if base.cumulative_loss > 0
                    else np.nan
                ),
                "ranking_spearman_vs_base": float(rho),
                f"top{top_k}_overlap": len(base_top & set(out.ranking[:top_k])) / max(1, top_k),
                "top1_changed": out.ranking[0] != base.ranking[0],
            }
        )

    for name, value in params.model_dump().items():
        for step in steps:
            perturbed = params.model_copy(update={name: value * (1.0 + step)})
            out = _run(urban_context, mobility_network, evidences, event_context, sim_config, weights, perturbed)
            record("synthesis_parameter", name, step, value * (1.0 + step), out)

    base_weights = weights.as_dict()
    for name in base_weights:
        for step in steps:
            perturbed_w = _perturbed_weights(base_weights, name, step)
            out = _run(urban_context, mobility_network, evidences, event_context, sim_config, perturbed_w, params)
            record("agent_weight", name, step, perturbed_w.as_dict()[name], out)

    return pd.DataFrame(rows)


def summarize_sensitivity(table: pd.DataFrame, top_k: int = 4) -> pd.DataFrame:
    """Per-parameter worst case across steps, sorted by the largest swing in maximum activity loss."""
    overlap = f"top{top_k}_overlap"
    summary = table.groupby(["group", "parameter"]).agg(
        max_abs_max_loss_delta=("max_loss_delta", lambda s: float(np.max(np.abs(s)))),
        max_abs_recovery_delta=("recovery_hours_delta", lambda s: float(np.max(np.abs(s)))),
        min_ranking_spearman=("ranking_spearman_vs_base", "min"),
        min_top_overlap=(overlap, "min"),
        top1_changed_any=("top1_changed", "any"),
    )
    return summary.sort_values("max_abs_max_loss_delta", ascending=False).reset_index()
