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

    def at_locations(self, lon: np.ndarray, lat: np.ndarray, start=None, end=None) -> Dict[str, np.ndarray]:
        rows = np.ones(len(self.times), dtype=bool)
        if start is not None:
            rows &= self.times >= pd.Timestamp(start)
        if end is not None:
            rows &= self.times < pd.Timestamp(end)
        rain = np.repeat(self._rain[rows][:, :1], len(lon), 1)
        return {"point_index": np.zeros(len(lon), dtype=int), "precip_mm": rain, "times": self.times[rows]}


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


# --------------------------------------------------------------------------------------------------------------------
# strict data access (2026-12-16): new periods are found, mismatched inputs raise instead of becoming NaN or zeros
# --------------------------------------------------------------------------------------------------------------------


def _write_product(path, start: str, hours: int, source: str) -> None:
    times = pd.date_range(start, periods=hours, freq="h").strftime("%Y-%m-%dT%H:%M").to_numpy().astype(str)
    np.savez_compressed(
        path,
        times=times,
        lon=np.array([116.3, 116.5]),
        lat=np.array([39.9, 40.0]),
        precip_mm=np.zeros((hours, 2), dtype=np.float32),
        source=np.asarray(source),
    )


def test_precipitation_products_are_found_by_year(tmp_path):
    _write_product(tmp_path / "gridded_hourly_precip.npz", "2023-08-25", 48, "default")
    _write_product(tmp_path / "gridded_hourly_precip_2027.npz", "2027-06-01", 48, "y2027")
    provider = LocalPrecipitationProvider(default_path=tmp_path / "gridded_hourly_precip.npz")
    assert provider.products() == {2027: tmp_path / "gridded_hourly_precip_2027.npz"}
    assert provider.load_precip(2027).source == "y2027"
    assert provider.load_precip(2026).source == "default" and provider.load_precip().source == "default"
    bundle = CityDataBundle("t", None, provider, None, None, None, None)
    assert bundle.precip_covering("2027-06-01 02:00+08:00", "2027-06-01 08:00+08:00").source == "y2027"
    with pytest.raises(ValueError, match="gridded_hourly_precip_<year>.npz"):
        bundle.precip_covering("2026-06-01 02:00+08:00", "2026-06-01 08:00+08:00")


def test_static_override_must_match_the_panel_units(tmp_path):
    (tmp_path / "features").mkdir()
    override = tmp_path / "features" / "static_1000m.csv"
    provider = LocalStaticFeatureProvider(grid_root=tmp_path)
    pd.DataFrame({"b_pop_density": [1.0]}, index=pd.Index(["u1"], name="unit_id")).to_csv(override)
    with pytest.raises(ValueError, match="lacks 1 of the 2 units"):
        provider.load_static_features("1000m", ["u1", "u2"])
    pd.DataFrame({"b_pop_density": [1.0, np.nan]}, index=pd.Index(["u2", "u1"], name="unit_id")).to_csv(override)
    with pytest.raises(ValueError, match="no static feature at all"):
        provider.load_static_features("1000m", ["u1", "u2"])
    pd.DataFrame({"b_pop_density": [2.0, 1.0]}, index=pd.Index(["u2", "u1"], name="unit_id")).to_csv(override)
    assert provider.load_static_features("1000m", ["u1", "u2"])["b_pop_density"].tolist() == [1.0, 2.0]
    pd.DataFrame({"pop": [2.0, 1.0]}, index=pd.Index(["u2", "u1"], name="unit_id")).to_csv(override)
    with pytest.raises(ValueError, match="start with 'b_'"):
        CityDataBundle("t", None, None, provider, None, None, None).load_static("1000m", ["u1", "u2"], validate=True)


def test_blocked_dates_require_the_holiday_calendar_of_the_event_year():
    times = pd.date_range("2027-05-01", periods=72, freq="h", tz="Asia/Shanghai")
    ev = EventSpec("NEWCITY_20270502_RAIN", pd.Timestamp("2027-05-02 08:00+08:00"), pd.Timestamp("2027-05-02 14:00+08:00"))
    bundle = CityDataBundle(
        "t", None, _InMemoryPrecipProvider(_InMemoryPrecip(times)), None, _InMemoryCalendar(), None, None
    )
    with pytest.raises(ValueError, match=r"no holiday period in \[2027\]"):
        bundle.blocked_dates([ev])


def test_run_inputs_hash_every_rainfall_product(tmp_path, monkeypatch):
    from urban_resilience.config import ProjectPaths
    from urban_resilience.grid.test_run import input_hashes

    (tmp_path / "beijing_sources").mkdir()
    _write_product(tmp_path / "beijing_sources" / "gridded_hourly_precip_2027.npz", "2027-06-01", 24, "y2027")
    monkeypatch.setattr(ProjectPaths, "DATA_DIR", tmp_path)
    hashed = input_hashes([], panel="no_such_panel")
    assert any(key.endswith("gridded_hourly_precip_2027.npz") for key in hashed)


def test_event_rain_features_use_only_the_precipitation_contract():
    """A rainfall source that implements only ``PrecipitationSeries`` (e.g. gauge stations) plugs into the features."""
    from urban_resilience.grid.features import event_exposure_features

    panel = _sample_panel()
    precip = _InMemoryPrecip(panel.timestamps)  # no nearest_index, no lattice arrays: protocol methods only
    ev = EventSpec("NEWCITY_20260502_RAIN", pd.Timestamp("2026-05-02 00:00+08:00"), pd.Timestamp("2026-05-02 12:00+08:00"))
    out = event_exposure_features(precip, panel.cells, ev)
    assert out["e_rain_total_mm"].tolist() == [24.0, 24.0]  # 12 wet hours x 2 mm
    late = EventSpec("NEWCITY_20260510_RAIN", pd.Timestamp("2026-05-10 00:00+08:00"), pd.Timestamp("2026-05-10 06:00+08:00"))
    assert event_exposure_features(precip, panel.cells, late)["e_rain_total_mm"].isna().all()  # not covered: unknown
