"""Contract and decoupling tests for the data interface abstraction layer."""

from __future__ import annotations

from dataclasses import replace
from typing import Dict, List, Optional, Sequence, Set

import numpy as np
import pandas as pd
import pytest

from urban_resilience.data import (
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
from urban_resilience.grid.evaluation import _feature_context
from urban_resilience.grid.measurement import baseline_exclusions
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec


class _InMemoryPrecip:
    def __init__(self, times: pd.DatetimeIndex):
        self.times = times
        self.source = "in-memory-test"
        self._rain = np.zeros((len(times), 2), dtype=float)
        self._rain[24:36, :] = 2.0  # one wet day

    def city_hourly(self, mask: Optional[np.ndarray] = None) -> pd.Series:
        vals = self._rain if mask is None else self._rain[:, mask]
        return pd.Series(np.nanmean(vals, axis=1), index=self.times, name="city_mean_mm")

    def city_daily(self) -> pd.DataFrame:
        hourly = pd.DataFrame(self._rain, index=self.times)
        daily = hourly.resample("D").sum(min_count=1)
        return pd.DataFrame({"city_mean_mm": daily.mean(axis=1), "max_point_mm": daily.max(axis=1)})

    def at_locations(self, lon: np.ndarray, lat: np.ndarray) -> Dict[str, np.ndarray]:
        return {"point_index": np.zeros(len(lon), dtype=int), "precip_mm": np.repeat(self._rain[:, :1], len(lon), 1)}


class _InMemoryMobility:
    def __init__(self, panel: GridPanel):
        self._panel = panel

    def load_panel(self, panel_name: str = "1000m") -> GridPanel:
        return self._panel

    def available_panels(self) -> List[str]:
        return ["1000m"]


class _InMemoryPrecipProvider:
    def __init__(self, series: _InMemoryPrecip):
        self._series = series

    def load_precip(self, year: Optional[int] = None) -> PrecipitationSeries:
        return self._series


class _InMemoryStatic:
    def load_static_features(self, panel_name: str, unit_ids: Sequence[str]) -> pd.DataFrame:
        return pd.DataFrame({"b_pop_density": np.arange(len(unit_ids), dtype=float)}, index=list(unit_ids))


class _InMemoryCalendar:
    def holiday_dates(self, pad_days: int = 0) -> Set[pd.Timestamp]:
        return {pd.Timestamp("2026-05-01")}

    def adjusted_workdays(self) -> Set[pd.Timestamp]:
        return set()

    def calendar_exclusions(self, holiday_pad_days: int = 1) -> Set[pd.Timestamp]:
        return {pd.Timestamp("2026-05-01")}


class _InMemoryEvents:
    def __init__(self, events: List[EventSpec]):
        self._events = events

    def load_events(self, eligible_only: bool = True) -> List[EventSpec]:
        return list(self._events)


class _InMemoryText:
    def load_text_evidence(self):
        return None


def _sample_panel() -> GridPanel:
    times = pd.date_range("2026-05-01", periods=72, freq="h", tz="Asia/Shanghai")
    cells = pd.DataFrame(
        {"longitude": [116.3, 116.4], "latitude": [39.9, 39.95], "x_km": [0.0, 8.5], "y_km": [0.0, 5.5]},
        index=pd.Index(["u1", "u2"], name="unit_id"),
    )
    return GridPanel(times, np.ones((72, 2), dtype=np.float32) * 100.0, np.ones(72, dtype=bool), cells, scale_m=1000)


def test_local_providers_conform_to_protocols():
    bundle = default_beijing_bundle()
    assert isinstance(bundle.mobility, MobilityProvider)
    assert isinstance(bundle.precipitation, PrecipitationProvider)
    assert isinstance(bundle.static_features, StaticFeatureProvider)
    assert isinstance(bundle.calendar, CalendarProvider)
    assert isinstance(bundle.events, EventRegistryProvider)
    assert isinstance(bundle.text_evidence, TextEvidenceProvider)
    assert isinstance(LocalMobilityProvider(), MobilityProvider)
    assert isinstance(LocalPrecipitationProvider(), PrecipitationProvider)
    assert isinstance(LocalStaticFeatureProvider(), StaticFeatureProvider)
    assert isinstance(LocalCalendarProvider(), CalendarProvider)
    assert isinstance(LocalEventRegistryProvider(), EventRegistryProvider)
    assert isinstance(LocalTextEvidenceProvider(), TextEvidenceProvider)


def test_contract_validators_accept_valid_and_reject_invalid():
    panel = _sample_panel()
    precip = _InMemoryPrecip(panel.timestamps)
    static = _InMemoryStatic().load_static_features("1000m", panel.unit_ids)

    validate_mobility_panel(panel)
    validate_precipitation(precip)
    validate_static_features(static, panel.unit_ids)

    naive_panel = GridPanel(panel.timestamps.tz_localize(None), panel.values, panel.valid_hour, panel.cells, 1000)
    with pytest.raises(ValueError, match="timezone-aware"):
        validate_mobility_panel(naive_panel)

    bad_static = pd.DataFrame({"pop_density": [1.0, 2.0]}, index=panel.unit_ids)
    with pytest.raises(ValueError, match="start with 'b_'"):
        validate_static_features(bad_static, panel.unit_ids)


def test_custom_in_memory_bundle_plugs_into_downstream_pipeline():
    panel = _sample_panel()
    precip = _InMemoryPrecip(panel.timestamps)
    ev = EventSpec("NEWCITY_20260502_RAIN", pd.Timestamp("2026-05-02 08:00+08:00"), pd.Timestamp("2026-05-02 14:00+08:00"))
    bundle = CityDataBundle(
        name="synthetic_city",
        mobility=_InMemoryMobility(panel),
        precipitation=_InMemoryPrecipProvider(precip),
        static_features=_InMemoryStatic(),
        calendar=_InMemoryCalendar(),
        events=_InMemoryEvents([ev]),
        text_evidence=_InMemoryText(),
        calibration_events=(),
    )
    assert bundle.test_event_ids() == ["NEWCITY_20260502_RAIN"]
    assert bundle.calibration_event_ids() == []

    ctx = _feature_context("1000m", bundle=bundle)
    assert ctx["panel"].unit_ids == ["u1", "u2"]
    assert list(ctx["static"].columns) == ["b_pop_density"]
    assert pd.Timestamp("2026-05-01") in ctx["holidays"]

    excl = baseline_exclusions(panel, bundle=bundle)
    assert pd.Timestamp("2026-05-01") in excl
    assert pd.Timestamp("2026-05-02") in excl

    # Swapping a single provider via dataclasses.replace works seamlessly
    swapped = replace(bundle, calibration_events=("NEWCITY_20260502_RAIN",))
    assert swapped.calibration_event_ids() == ["NEWCITY_20260502_RAIN"]
    assert swapped.test_event_ids() == []
