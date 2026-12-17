"""Data abstraction layer and public-data converters for the grid resilience pipeline.

Exports:
* Abstract data-source protocols and ``CityDataBundle`` (:mod:`urban_resilience.data.interfaces`)
* Default Beijing local-filesystem providers (:mod:`urban_resilience.data.local_beijing`)
"""

from urban_resilience.data.interfaces import (
    CalendarProvider,
    CityDataBundle,
    EventRegistryProvider,
    MobilityProvider,
    PrecipitationProvider,
    PrecipitationSeries,
    StaticFeatureProvider,
    TextEvidenceProvider,
    require_calendar_years,
    require_precip_coverage,
    validate_mobility_panel,
    validate_precipitation,
    validate_static_features,
)
from urban_resilience.data.local_beijing import (
    BEIJING_CALIBRATION_EVENTS,
    LocalCalendarProvider,
    LocalEventRegistryProvider,
    LocalMobilityProvider,
    LocalPrecipitationProvider,
    LocalStaticFeatureProvider,
    LocalTextEvidenceProvider,
    default_beijing_bundle,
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
    "default_beijing_bundle",
    "require_calendar_years",
    "require_precip_coverage",
    "validate_mobility_panel",
    "validate_precipitation",
    "validate_static_features",
]
