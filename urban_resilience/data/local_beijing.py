"""Default local-filesystem adapters for the Beijing dataset.

Every hardcoded path previously scattered across ``evaluation.py``, ``measurement.py``, ``injection.py``, and
``targets.py`` lives here behind the abstract protocols of :mod:`urban_resilience.data.interfaces`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Set

import pandas as pd

from urban_resilience.config import ProjectPaths
from urban_resilience.core.events import EventSpec
from urban_resilience.core.panel import GridPanel
from urban_resilience.data import registry, text_evidence
from urban_resilience.data.calendar import load_adjusted_workdays, load_calendar_exclusions, load_holiday_dates
from urban_resilience.data.gridded_precip import DEFAULT_PATH as DEFAULT_PRECIP_PATH, GriddedPrecip
from urban_resilience.data.interfaces import CityDataBundle
from urban_resilience.data.static_features import panel_static_features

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


YEAR_PRODUCT = re.compile(r"gridded_hourly_precip_(\d{4})\.npz")


@dataclass
class LocalPrecipitationProvider:
    """Loads gridded hourly precipitation archives: ``gridded_hourly_precip_<year>.npz`` for that year when present,
    else the default archive (2023-24).

    ``by_year`` maps years to archives; left as None, every ``gridded_hourly_precip_<year>.npz`` next to
    ``default_path`` is found automatically, so a new period needs a file, not a code change. A year without its own
    archive falls back to the default one, and ``CityDataBundle.precip_covering`` then refuses it unless it covers
    the requested hours."""

    default_path: Path = field(default_factory=lambda: DEFAULT_PRECIP_PATH)
    by_year: Optional[Dict[int, Path]] = None

    def products(self) -> Dict[int, Path]:
        """Year -> archive of the year-specific products (existing files only)."""
        if self.by_year is not None:
            return {year: Path(path) for year, path in self.by_year.items() if Path(path).is_file()}
        found: Dict[int, Path] = {}
        for path in sorted(Path(self.default_path).parent.glob("gridded_hourly_precip_*.npz")):
            match = YEAR_PRODUCT.fullmatch(path.name)
            if match:
                found[int(match.group(1))] = path
        return found

    def load_precip(self, year: Optional[int] = None) -> GriddedPrecip:
        path = self.products().get(int(year)) if year is not None else None
        return GriddedPrecip(path or self.default_path)


@dataclass
class LocalStaticFeatureProvider:
    """Loads a precomputed ``static_<panel>.csv`` override when present, else aggregates the 500 m static caches
    (``data.static_features``; the caches are built by ``build-grid-features``).

    The one source of ``b_`` features for every consumer (event features, placebo benchmarks, cases), so an event and
    its placebo windows never see different static features. Units missing from an override, or without any static
    value (no member cell), raise instead of entering the models as NaN rows."""

    grid_root: Path = field(default_factory=lambda: ProjectPaths.OUTPUTS_DIR / "grid")
    mobility: Optional[LocalMobilityProvider] = None
    _computed: Dict[str, pd.DataFrame] = field(default_factory=dict, init=False, repr=False)

    def _panel_features(self, panel_name: str) -> pd.DataFrame:
        if panel_name not in self._computed:
            mob = self.mobility or LocalMobilityProvider(self.grid_root)
            panel = mob.load_panel(panel_name)
            base_cells = mob.load_panel("500m").cells
            self._computed[panel_name] = panel_static_features(
                base_cells, {panel_name: panel}, self.grid_root / "features", self.grid_root / "expanded_500m"
            )[panel_name]
        return self._computed[panel_name]

    def load_static_features(self, panel_name: str, unit_ids: Sequence[str]) -> pd.DataFrame:
        ids = [str(u) for u in unit_ids]
        override = self.grid_root / "features" / f"static_{panel_name}.csv"
        if override.is_file():
            table = pd.read_csv(override, index_col=0, dtype={0: str})
            table.index = table.index.astype(str)
            missing = pd.Index(ids).difference(table.index)
            if len(missing):
                raise ValueError(
                    f"{override} lacks {len(missing)} of the {len(ids)} units of panel {panel_name!r} "
                    f"(e.g. {list(missing[:3])}): its unit ids do not match the panel"
                )
            frame = table.reindex(ids)
        else:
            table = self._panel_features(panel_name)
            frame = table.set_axis(table.index.astype(str)).reindex(ids)
        empty = frame.index[frame.isna().all(axis=1)]
        if len(empty):
            raise ValueError(
                f"{len(empty)} units of panel {panel_name!r} have no static feature at all (e.g. {list(empty[:3])}): "
                "unit ids that are not in the panel, or units without member cells"
            )
        return frame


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
        return registry.load_grid_events(self.registry_path, eligible_only=eligible_only)


@dataclass
class LocalTextEvidenceProvider:
    """Loads warning texts and impact records from ``data/beijing_sources/text/``."""

    warnings_path: Optional[Path] = None
    impacts_path: Optional[Path] = None

    def load_text_evidence(self):
        return text_evidence.TextEvidence.load(
            warnings_path=self.warnings_path or text_evidence.WARNINGS_PATH,
            impacts_path=self.impacts_path or text_evidence.IMPACTS_PATH,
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
        precipitation=LocalPrecipitationProvider(default_path=s_root / "gridded_hourly_precip.npz"),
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
