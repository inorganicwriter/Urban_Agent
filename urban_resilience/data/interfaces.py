"""Abstract data-source interfaces (Protocols), contract checks, and the unified CityDataBundle.

Why this layer exists
---------------------
Scientific and agent modules under ``urban_resilience/grid/`` should depend only on *data contracts*
(``GridPanel``, hourly/daily precipitation series, ``b_`` static features, calendar dates, ``EventSpec`` lists, and
``TextEvidence``), never on concrete file paths, file formats (HDF5/NPZ/CSV/Parquet), or city-specific registries.

When a new dataset, year, rainfall product (e.g. CMPA / gauge stations / IMERG), or city arrives, implement only the
relevant Provider protocol below and plug it into a ``CityDataBundle`` without touching any downstream algorithm.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, Sequence, Set, runtime_checkable

import numpy as np
import pandas as pd

from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec


@runtime_checkable
class MobilityProvider(Protocol):
    """Provides hourly spatial mobility panels (e.g. 500 m / 1000 m / 2000 m inflow or adaptive panels)."""

    def load_panel(self, panel_name: str = "1000m") -> GridPanel:
        """Returns a validated ``GridPanel`` for ``panel_name`` (e.g. ``'500m'``, ``'1000m'``, ``'expanded'``)."""
        ...

    def available_panels(self) -> List[str]:
        """Lists panel names available from this provider."""
        ...


@runtime_checkable
class PrecipitationSeries(Protocol):
    """Loaded hourly/daily precipitation object consumed by screening, features, and targets."""

    times: pd.DatetimeIndex
    source: str

    def city_hourly(self, mask: Optional[np.ndarray] = None) -> pd.Series:
        """Citywide mean hourly precipitation (mm/h), indexed by tz-aware local timestamps."""
        ...

    def city_daily(self) -> pd.DataFrame:
        """Daily summary with columns ``city_mean_mm`` and ``max_point_mm``."""
        ...

    def at_locations(self, lon: np.ndarray, lat: np.ndarray) -> Dict[str, np.ndarray]:
        """Hourly precipitation (T, N) matched to the given coordinates (dict containing ``precip_mm``)."""
        ...


@runtime_checkable
class PrecipitationProvider(Protocol):
    """Selects and loads the appropriate precipitation product for a period or year."""

    def load_precip(self, year: Optional[int] = None) -> PrecipitationSeries:
        """Returns a ``PrecipitationSeries`` covering ``year`` (or the default period when ``year`` is None)."""
        ...


@runtime_checkable
class StaticFeatureProvider(Protocol):
    """Provides time-invariant built-environment features (``b_`` prefix) aligned to a panel's units."""

    def load_static_features(self, panel_name: str, unit_ids: Sequence[str]) -> pd.DataFrame:
        """Returns a DataFrame indexed by ``unit_ids`` with ``b_*`` numeric feature columns."""
        ...


@runtime_checkable
class CalendarProvider(Protocol):
    """Provides official holiday periods and adjusted workdays (e.g. 调休上班日) for baseline/placebo exclusions."""

    def holiday_dates(self, pad_days: int = 0) -> Set[pd.Timestamp]:
        """Dates covered by official holiday periods, optionally padded by ``pad_days`` on both sides."""
        ...

    def adjusted_workdays(self) -> Set[pd.Timestamp]:
        """Weekend dates worked in exchange for holidays."""
        ...

    def calendar_exclusions(self, holiday_pad_days: int = 1) -> Set[pd.Timestamp]:
        """Combined dates excluded from hour-of-week baselines and placebo windows."""
        ...


@runtime_checkable
class EventRegistryProvider(Protocol):
    """Reads and writes weather-screened event specifications."""

    def load_events(self, eligible_only: bool = True) -> List[EventSpec]:
        """Returns registered events (eligible ones only by default)."""
        ...


@runtime_checkable
class TextEvidenceProvider(Protocol):
    """Provides optional warning texts and physical impact records (e.g. waterlogging, road closures)."""

    def load_text_evidence(self) -> Any:
        """Returns a ``TextEvidence``-compatible object (may be empty/disconnected when unavailable)."""
        ...


# ---------------------------------------------------------------------------------------------------------------
# Contract validators (defensive checks for newly plugged-in data sources)
# ---------------------------------------------------------------------------------------------------------------


def validate_mobility_panel(panel: GridPanel) -> None:
    """Validates the structural contract required by all downstream resilience modules."""
    if panel.timestamps.tz is None:
        raise ValueError("GridPanel.timestamps must be timezone-aware")
    required_cell_cols = {"longitude", "latitude"}
    missing = required_cell_cols - set(panel.cells.columns)
    if missing:
        raise ValueError(f"GridPanel.cells is missing required columns: {sorted(missing)}")
    if panel.values.shape != (len(panel.timestamps), len(panel.cells)):
        raise ValueError("GridPanel.values shape does not match (timestamps, cells)")


def validate_precipitation(precip: PrecipitationSeries) -> None:
    """Validates that a precipitation source exposes tz-aware hourly and daily summaries."""
    if precip.times.tz is None:
        raise ValueError("PrecipitationSeries.times must be timezone-aware")
    daily = precip.city_daily()
    missing = {"city_mean_mm", "max_point_mm"} - set(daily.columns)
    if missing:
        raise ValueError(f"PrecipitationSeries.city_daily() missing columns: {sorted(missing)}")


def validate_static_features(frame: pd.DataFrame, unit_ids: Sequence[str]) -> None:
    """Validates alignment and naming of static built-environment features."""
    if len(frame) != len(unit_ids) or list(frame.index.astype(str)) != [str(u) for u in unit_ids]:
        raise ValueError("Static features index must match the requested unit_ids in order")
    non_b = [c for c in frame.columns if not str(c).startswith("b_")]
    if non_b:
        raise ValueError(f"Static feature columns must start with 'b_': unexpected {non_b[:5]}")


# ---------------------------------------------------------------------------------------------------------------
# Unified bundle
# ---------------------------------------------------------------------------------------------------------------


@dataclass
class CityDataBundle:
    """Unified entry point bundling all six data providers for one city/study.

    Downstream pipelines can accept an optional ``CityDataBundle`` (defaulting to the local Beijing bundle), making
    it trivial to swap any single data source (e.g. replace Open-Meteo rainfall with gauge stations, or swap Beijing
    for another city) without editing scientific or agent code.
    """

    name: str
    mobility: MobilityProvider
    precipitation: PrecipitationProvider
    static_features: StaticFeatureProvider
    calendar: CalendarProvider
    events: EventRegistryProvider
    text_evidence: TextEvidenceProvider
    calibration_events: Sequence[str] = ()

    def load_panel(self, panel_name: str = "1000m", validate: bool = False) -> GridPanel:
        panel = self.mobility.load_panel(panel_name)
        if validate:
            validate_mobility_panel(panel)
        return panel

    def load_precip(self, year: Optional[int] = None, validate: bool = False) -> PrecipitationSeries:
        precip = self.precipitation.load_precip(year=year)
        if validate:
            validate_precipitation(precip)
        return precip

    def load_static(self, panel_name: str, unit_ids: Sequence[str], validate: bool = False) -> pd.DataFrame:
        frame = self.static_features.load_static_features(panel_name, unit_ids)
        if validate:
            validate_static_features(frame, unit_ids)
        return frame

    def test_event_ids(self) -> List[str]:
        """Eligible events that are not in ``calibration_events``."""
        calib = set(self.calibration_events)
        return [e.event_id for e in self.events.load_events(eligible_only=True) if e.event_id not in calib]

    def calibration_event_ids(self) -> List[str]:
        """Eligible events belonging to ``calibration_events``."""
        calib = set(self.calibration_events)
        return [e.event_id for e in self.events.load_events(eligible_only=True) if e.event_id in calib]


__all__ = [
    "CalendarProvider",
    "CityDataBundle",
    "EventRegistryProvider",
    "MobilityProvider",
    "PrecipitationProvider",
    "PrecipitationSeries",
    "StaticFeatureProvider",
    "TextEvidenceProvider",
    "validate_mobility_panel",
    "validate_precipitation",
    "validate_static_features",
]
