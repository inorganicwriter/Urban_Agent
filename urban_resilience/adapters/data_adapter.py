"""Data adapters: translates external datasets and legacy grid cases into domain ``AgentContext`` objects."""

from __future__ import annotations

from urban_resilience.data import (
    BEIJING_CALIBRATION_EVENTS,
    CalendarProvider,
    CityDataBundle,
    EventRegistryProvider,
    LocalCalendarProvider,
    LocalEventRegistryProvider,
    LocalMobilityProvider,
    LocalPrecipitationProvider,
    LocalStaticFeatureProvider,
    LocalTextEvidenceProvider,
    MobilityProvider,
    PrecipitationProvider,
    PrecipitationSeries,
    StaticFeatureProvider,
    TextEvidenceProvider,
    default_beijing_bundle,
    validate_mobility_panel,
    validate_precipitation,
    validate_static_features,
)
from urban_resilience.domain import AgentContext


def area_case_to_context(case) -> AgentContext:
    """Translates a grid ``AreaCase`` into a domain ``AgentContext``."""
    return AgentContext(
        subject_id=str(case.area_id),
        event_id=str(case.event_id),
        evidence=dict(case.evidence),
        event_context=dict(case.event_context),
        memory=list(case.memory),
        metadata={"kind": "mechanism_area"},
    )


def unit_case_to_context(case, event_id: str = "") -> AgentContext:
    """Translates a grid ``UnitCase`` (H-B hard case) into a domain ``AgentContext``."""
    return AgentContext(
        subject_id=str(case.unit_id),
        event_id=event_id,
        evidence={
            "base_pred": case.base_pred,
            "pred_a": case.pred_a,
            "neighbour_pred": case.neighbour_pred,
            "residual_sd": case.residual_sd,
            **dict(case.features),
        },
        event_context=dict(case.event_context),
        metadata={"kind": "hard_case", "flags": list(case.flags), "priority": case.priority},
    )


__all__ = [
    "BEIJING_CALIBRATION_EVENTS",
    "CalendarProvider",
    "CityDataBundle",
    "EventRegistryProvider",
    "LocalCalendarProvider",
    "LocalEventRegistryProvider",
    "LocalMobilityProvider",
    "LocalPrecipitationProvider",
    "LocalStaticFeatureProvider",
    "LocalTextEvidenceProvider",
    "MobilityProvider",
    "PrecipitationProvider",
    "PrecipitationSeries",
    "StaticFeatureProvider",
    "TextEvidenceProvider",
    "area_case_to_context",
    "default_beijing_bundle",
    "unit_case_to_context",
    "validate_mobility_panel",
    "validate_precipitation",
    "validate_static_features",
]
