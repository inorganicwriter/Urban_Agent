"""Default local-filesystem adapters for the Beijing dataset.

Every hardcoded path previously scattered across ``evaluation.py``, ``measurement.py``, ``injection.py``, and
``targets.py`` lives here behind the abstract protocols of :mod:`urban_resilience.data.interfaces`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set

import pandas as pd

from urban_resilience.config import ProjectPaths
from urban_resilience.data.gridded_precip import DEFAULT_PATH as DEFAULT_PRECIP_PATH, GriddedPrecip
from urban_resilience.data.interfaces import CityDataBundle
from urban_resilience.grid.baseline import (
    load_adjusted_workdays,
    load_calendar_exclusions,
    load_holiday_dates,
)
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec

BEIJING_CALIBRATION_EVENTS = (
    "BJGRID_20230908_RAIN",
    "BJGRID_20230917_RAIN",
    "BJGRID_20240519_RAIN",
    "BJGRID_20240524_RAIN",
)


@dataclass
class LocalMobilityProvider:
    """Loads derived ``GridPanel`` directories under ``grid_root`` (e.g. ``outputs/grid/inflow_1000m``)."""

    grid_root: Path = field(default_factory=lambda: ProjectPaths.OUTPUTS_DIR / "grid")

    def load_panel(self, panel_name: str = "1000m") -> GridPanel:
        if panel_name == "expanded":
            return GridPanel.load(self.grid_root / "expanded_500m")
        scale_m = int(panel_name[:-1]) if str(panel_name).endswith("m") else int(panel_name)
        return GridPanel.load(self.grid_root / f"inflow_{scale_m}m")

    def available_panels(self) -> List[str]:
        found: List[str] = []
        if not self.grid_root.is_dir():
            return found
        for child in sorted(self.grid_root.iterdir()):
            if child.is_dir() and child.name.startswith("inflow_") and (child / "meta.json").is_file():
                found.append(child.name.removeprefix("inflow_"))
        if (self.grid_root / "expanded_500m" / "meta.json").is_file():
            found.append("expanded")
        return found


@dataclass
class LocalPrecipitationProvider:
    """Loads gridded hourly precipitation archives, selecting a year-specific file when available."""

    default_path: Path = field(default_factory=lambda: DEFAULT_PRECIP_PATH)
    by_year: Dict[int, Path] = field(
        default_factory=lambda: {
            2026: ProjectPaths.DATA_DIR / "beijing_sources" / "gridded_hourly_precip_2026.npz",
        }
    )

    def load_precip(self, year: Optional[int] = None) -> GriddedPrecip:
        if year is not None:
            for min_year in sorted(self.by_year, reverse=True):
                candidate = self.by_year[min_year]
                if year >= min_year and candidate.is_file():
                    return GriddedPrecip(candidate)
        return GriddedPrecip(self.default_path)


@dataclass
class LocalStaticFeatureProvider:
    """Loads precomputed ``static_<panel>.csv`` overrides when present, else computes from 500 m static rasters."""

    grid_root: Path = field(default_factory=lambda: ProjectPaths.OUTPUTS_DIR / "grid")
    mobility: Optional[LocalMobilityProvider] = None

    def load_static_features(self, panel_name: str, unit_ids: Sequence[str]) -> pd.DataFrame:
        override = self.grid_root / "features" / f"static_{panel_name}.csv"
        if override.is_file():
            return pd.read_csv(override, index_col=0, dtype={0: str}).reindex(unit_ids)
        from urban_resilience.grid.static_features import static_features_for_panels

        mob = self.mobility or LocalMobilityProvider(self.grid_root)
        panel = mob.load_panel(panel_name)
        base_cells = mob.load_panel("500m").cells
        return static_features_for_panels(base_cells, {panel_name: panel})[panel_name].reindex(unit_ids)


@dataclass
class LocalCalendarProvider:
    """Reads holiday periods and adjusted workdays from ``holiday_calendar.json``."""

    calendar_path: Path = field(
        default_factory=lambda: ProjectPaths.DATA_DIR / "beijing_sources" / "holiday_calendar.json"
    )

    def holiday_dates(self, pad_days: int = 0) -> Set[pd.Timestamp]:
        return load_holiday_dates(self.calendar_path, pad_days=pad_days)

    def adjusted_workdays(self) -> Set[pd.Timestamp]:
        return load_adjusted_workdays(self.calendar_path)

    def calendar_exclusions(self, holiday_pad_days: int = 1) -> Set[pd.Timestamp]:
        return load_calendar_exclusions(self.calendar_path, holiday_pad_days=holiday_pad_days)


@dataclass
class LocalEventRegistryProvider:
    """Reads weather-screened events from ``grid_events.json``."""

    registry_path: Path = field(
        default_factory=lambda: ProjectPaths.DATA_DIR / "beijing_sources" / "grid_events.json"
    )

    def load_events(self, eligible_only: bool = True) -> List[EventSpec]:
        from urban_resilience.grid.targets import load_grid_events

        return load_grid_events(self.registry_path, eligible_only=eligible_only)


@dataclass
class LocalTextEvidenceProvider:
    """Loads warning texts and impact records from ``data/beijing_sources/text/``."""

    warnings_path: Optional[Path] = None
    impacts_path: Optional[Path] = None

    def load_text_evidence(self):
        from urban_resilience.grid.text_evidence import IMPACTS_PATH, WARNINGS_PATH, TextEvidence

        return TextEvidence.load(
            warnings_path=self.warnings_path or WARNINGS_PATH,
            impacts_path=self.impacts_path or IMPACTS_PATH,
        )


def default_beijing_bundle(
    grid_root: Optional[Path] = None,
    sources_root: Optional[Path] = None,
) -> CityDataBundle:
    """Builds the default Beijing ``CityDataBundle`` backed by the repository's standard directories."""
    g_root = Path(grid_root) if grid_root else ProjectPaths.OUTPUTS_DIR / "grid"
    s_root = Path(sources_root) if sources_root else ProjectPaths.DATA_DIR / "beijing_sources"
    mobility = LocalMobilityProvider(g_root)
    return CityDataBundle(
        name="beijing",
        mobility=mobility,
        precipitation=LocalPrecipitationProvider(
            default_path=s_root / "gridded_hourly_precip.npz",
            by_year={2026: s_root / "gridded_hourly_precip_2026.npz"},
        ),
        static_features=LocalStaticFeatureProvider(g_root, mobility=mobility),
        calendar=LocalCalendarProvider(s_root / "holiday_calendar.json"),
        events=LocalEventRegistryProvider(s_root / "grid_events.json"),
        text_evidence=LocalTextEvidenceProvider(
            warnings_path=s_root / "text" / "warnings.csv",
            impacts_path=s_root / "text" / "impacts.csv",
        ),
        calibration_events=BEIJING_CALIBRATION_EVENTS,
    )


__all__ = [
    "BEIJING_CALIBRATION_EVENTS",
    "LocalCalendarProvider",
    "LocalEventRegistryProvider",
    "LocalMobilityProvider",
    "LocalPrecipitationProvider",
    "LocalStaticFeatureProvider",
    "LocalTextEvidenceProvider",
    "default_beijing_bundle",
]
