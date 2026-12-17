"""Regression tests for the robustness fixes of 2026-12-15: rainfall products per period, registry rebuilds that keep
other periods' events, resume checks of the test run, LLM retries, torn JSON lines, NaN p-values and NaN tool
outputs in the offline stand-in."""

from __future__ import annotations

import email.message
import io
import json
from typing import Optional

import numpy as np
import pandas as pd
import pytest

from tests.test_grid_response import _panel as response_panel, _spec as response_spec
from urban_resilience.adapters import JsonlSessionStore
from urban_resilience.data import CityDataBundle, require_precip_coverage
from urban_resilience.grid.agentic import LLMAgentPolicy, UnitCase
from urban_resilience.grid.evaluation import _context_for_event, combined_placebo_test
from urban_resilience.grid.features import event_exposure_features
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec, compute_response, placebo_test
from urban_resilience.grid.targets import build_grid_event_registry
from urban_resilience.grid.test_run import ScriptedRuleClient, environment, resume_mismatches
from urban_resilience.llm.client import EnvironmentConfiguredLLMClient

TZ = "Asia/Shanghai"


class FakePrecip:
    """Hourly rainfall at two lattice points; ``wet_days`` get 3 mm/h from 08:00 to 15:00."""

    def __init__(self, start: str, days: int, wet_days=(), source: str = "fake"):
        self.times = pd.date_range(start, periods=24 * days, freq="h", tz=TZ)
        self.source = source
        self.lon = np.array([116.3, 116.5])
        self.lat = np.array([39.9, 40.0])
        self.precip = np.zeros((len(self.times), 2))
        for day in wet_days:
            rows = (self.times.normalize() == pd.Timestamp(day, tz=TZ)) & (self.times.hour >= 8) & (self.times.hour < 15)
            self.precip[rows] = 3.0

    def city_hourly(self, mask: Optional[np.ndarray] = None) -> pd.Series:
        return pd.Series(self.precip.mean(axis=1), index=self.times, name="city_mean_mm")

    def city_daily(self) -> pd.DataFrame:
        daily = pd.DataFrame(self.precip, index=self.times).resample("D").sum(min_count=1)
        return pd.DataFrame({"city_mean_mm": daily.mean(axis=1), "max_point_mm": daily.max(axis=1)})

    def nearest_index(self, lon, lat):
        return np.zeros(len(np.asarray(lon)), dtype=int)

    def at_locations(self, lon, lat, start=None, end=None):
        rows = np.ones(len(self.times), dtype=bool)
        if start is not None:
            rows &= self.times >= pd.Timestamp(start)
        if end is not None:
            rows &= self.times < pd.Timestamp(end)
        idx = self.nearest_index(lon, lat)
        return {"point_index": idx, "precip_mm": self.precip[rows][:, idx], "times": self.times[rows]}


class ByYearProvider:
    def __init__(self, products, default):
        self.products, self.default = products, default

    def load_precip(self, year: Optional[int] = None):
        return self.products.get(year, self.default)


CALIB = FakePrecip("2023-09-01", 10, wet_days=["2023-09-03"], source="calibration")
TEST = FakePrecip("2026-05-01", 10, wet_days=["2026-05-04"], source="test")


def _event(day: str, event_id: str) -> EventSpec:
    onset = pd.Timestamp(f"{day} 08:00", tz=TZ)
    return EventSpec(event_id, onset, onset + pd.Timedelta(hours=4))


def _bundle(provider) -> CityDataBundle:
    return CityDataBundle("t", None, provider, None, None, None, None)


# ----------------------------------------------------------------------------------------- rainfall product per period
def test_exposure_features_are_missing_not_zero_outside_the_product():
    cells = pd.DataFrame({"longitude": [116.4], "latitude": [39.9]}, index=["a"])
    covered = event_exposure_features(CALIB, cells, _event("2023-09-03", "E1"))
    assert covered.loc["a", "e_rain_total_mm"] == pytest.approx(12.0)
    outside = event_exposure_features(CALIB, cells, _event("2026-05-04", "E2"))
    assert np.isnan(outside.loc["a", "e_rain_total_mm"]) and np.isnan(outside.loc["a", "e_rain_max_hourly_mm"])


def test_require_precip_coverage():
    require_precip_coverage(CALIB, "2023-09-03 08:00+08:00", "2023-09-03 12:00+08:00")
    with pytest.raises(ValueError, match="covers"):
        require_precip_coverage(CALIB, "2026-05-04 08:00+08:00", "2026-05-04 12:00+08:00")


def test_blocked_dates_use_each_periods_product_and_refuse_a_missing_one():
    events = [_event("2023-09-05", "A"), _event("2026-05-06", "B")]
    blocked = _bundle(ByYearProvider({2026: TEST}, CALIB)).blocked_dates(events)
    assert pd.Timestamp("2023-09-03") in blocked and pd.Timestamp("2026-05-04") in blocked
    assert pd.Timestamp("2026-05-06") in blocked  # event window
    with pytest.raises(ValueError, match="covers"):  # no 2026 product: the calibration one must not stand in
        _bundle(ByYearProvider({}, CALIB)).blocked_dates(events)


def test_feature_context_switches_to_the_events_product():
    ctx = {"precip": CALIB, "wet": {pd.Timestamp("2023-09-03")}}
    same = _context_for_event(ctx, _event("2023-09-05", "A"), bundle=_bundle(ByYearProvider({2026: TEST}, CALIB)))
    assert same is ctx
    switched = _context_for_event(ctx, _event("2026-05-06", "B"), bundle=_bundle(ByYearProvider({2026: TEST}, CALIB)))
    assert switched["precip"] is TEST and pd.Timestamp("2026-05-04") in switched["wet"]


# ----------------------------------------------------------------------------------------- registry rebuild
def _registry_panel() -> GridPanel:
    ts = pd.date_range("2023-09-01", periods=24 * 10, freq="h", tz=TZ)
    cells = pd.DataFrame({"longitude": [116.4, 116.5], "latitude": [39.9, 40.0]}, index=["u1", "u2"])
    return GridPanel(ts, np.ones((len(ts), 2), np.float32), np.ones(len(ts), bool), cells)


def test_registry_rebuild_keeps_events_outside_the_screened_period(tmp_path):
    path = tmp_path / "grid_events.json"
    other = {"event_id": "BJGRID_20260516_RAIN", "onset": "2026-05-16T08:00:00+08:00", "flags": {"eligible": True}}
    stale = {"event_id": "STALE", "onset": "2023-09-07T08:00:00+08:00", "flags": {"eligible": True}}
    path.write_text(json.dumps({"events": [other, stale]}), encoding="utf-8")
    records = build_grid_event_registry(_registry_panel(), CALIB, {}, path)
    ids = [r["event_id"] for r in records]
    assert ids == ["BJGRID_20230903_RAIN", "BJGRID_20260516_RAIN"]  # re-screened, plus the other period's event
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["kept_outside_screened_period"]["event_ids"] == ["BJGRID_20260516_RAIN"]
    assert payload["events"][1] == other  # kept verbatim

    path.write_text(json.dumps({"events": [stale]}), encoding="utf-8")
    build_grid_event_registry(_registry_panel(), CALIB, {}, path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert "kept_outside_screened_period" not in payload  # unchanged layout when nothing is kept
    assert [r["event_id"] for r in payload["events"]] == ["BJGRID_20230903_RAIN"]


# ----------------------------------------------------------------------------------------- test-run resume
def test_resume_mismatches_flags_commit_inputs_and_settings():
    manifest = {
        "git": {"commit": "aaa"},
        "events": ["E1", "E2"],
        "per_stratum": 40,
        "inputs_sha256": {"panel": "1", "registry": "2"},
        "environment": environment(),
    }
    state = {"events": ["E1", "E2"], "per_stratum": 40, "inputs_sha256": {"panel": "1", "registry": "2"}}
    assert resume_mismatches(manifest, state, {"commit": "aaa"}) == []
    changed = resume_mismatches(
        manifest, {**state, "per_stratum": 20, "inputs_sha256": {"panel": "1", "registry": "9"}}, {"commit": "bbb"}
    )
    assert changed[0].startswith("code commit") and "per_stratum" in changed
    assert any(c.startswith("inputs_sha256 (registry") for c in changed)
    older = {**manifest, "environment": {"python": "0.0", "packages": {}}}
    assert "environment python" in resume_mismatches(older, state, {"commit": "aaa"})


# ----------------------------------------------------------------------------------------- LLM client
class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _body(content):
    return json.dumps({"model": "m", "choices": [{"message": {"content": content}, "finish_reason": "length"}]})


def _client(monkeypatch, replies):
    monkeypatch.setenv("URBAN_LLM_API_KEY", "test-key")
    monkeypatch.setattr("urban_resilience.llm.client.time.sleep", lambda s: None)
    calls = []

    def urlopen(req, timeout=0):
        calls.append(timeout)
        item = replies[min(len(calls) - 1, len(replies) - 1)]
        if isinstance(item, BaseException):
            raise item
        return _Response(item.encode())

    monkeypatch.setattr("urllib.request.urlopen", urlopen)
    return EnvironmentConfiguredLLMClient(), calls


def test_llm_client_retries_timeouts_resets_and_rate_limits(monkeypatch):
    import urllib.error

    headers = email.message.Message()
    headers["Retry-After"] = "1"
    limited = urllib.error.HTTPError("u", 429, "busy", headers, io.BytesIO(b"slow down"))
    client, calls = _client(
        monkeypatch, [TimeoutError("read timed out"), ConnectionResetError(10054, "reset"), limited, _body('{"a": 1}')]
    )
    assert client.complete_json([{"role": "user", "content": "x"}]) == {"a": 1}
    assert len(calls) == 4 and calls[0] == client.timeout == 120.0


def test_llm_client_does_not_retry_client_errors_and_rejects_empty_replies(monkeypatch):
    import urllib.error

    bad = urllib.error.HTTPError("u", 400, "bad", email.message.Message(), io.BytesIO(b"bad request"))
    client, calls = _client(monkeypatch, [bad])
    with pytest.raises(RuntimeError, match="400"):
        client.complete_json([{"role": "user", "content": "x"}])
    assert len(calls) == 1
    client, _ = _client(monkeypatch, [_body(None)])
    with pytest.raises(ValueError, match="no text content"):
        client.complete_json([{"role": "user", "content": "x"}])


def test_llm_client_gives_up_after_max_attempts(monkeypatch):
    client, calls = _client(monkeypatch, [TimeoutError("read timed out")])
    with pytest.raises(RuntimeError, match="TimeoutError"):
        client.complete_json([{"role": "user", "content": "x"}])
    assert len(calls) == client.max_attempts


# ----------------------------------------------------------------------------------------- torn JSON lines
def test_store_skips_a_torn_line_and_never_fuses_a_new_record_with_it(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text(json.dumps({"event_id": "E", "area_id": "a", "error": None}) + "\n" + '{"event_id": "E", "ar')
    store = JsonlSessionStore(path, subject_key="area_id")
    assert list(store.load_records()) == [("E", "a")] and store.skipped_lines == [2]
    store.append_record({"event_id": "E", "area_id": "b", "error": None})
    assert sorted(store.load_records()) == [("E", "a"), ("E", "b")]


# ----------------------------------------------------------------------------------------- small fixes
def test_placebo_p_is_missing_for_units_without_an_event_value():
    panel = response_panel(noise=0.03, seed=1)
    event = compute_response(panel, response_spec())
    per_unit = placebo_test(panel, response_spec(), event, exclude_dates=[], max_weeks=4)["per_unit"]
    assert np.isnan(event.metrics.loc["c5", "drop"]) and np.isnan(per_unit.loc["c5", "drop_p"])
    assert np.isfinite(per_unit.loc["c0", "drop_p"])


def test_combined_placebo_test_skips_unavailable_targets():
    unavailable = {"event": "E", "target": "t", "status": "target_unavailable"}
    assert combined_placebo_test([unavailable])["decision"] == "inconclusive"


def test_scripted_client_handles_nan_tool_outputs():
    case = UnitCase(
        "u1",
        0.5,
        0.4,
        float("nan"),
        0.2,
        {"m_valid_days": 50.0},
        flags=["insufficient_evidence"],
        event_context={"median_valid_days": 50.0, "event_has_rain_history": False},
    )
    decision = LLMAgentPolicy(ScriptedRuleClient()).decide(case)
    assert decision.action in ("keep", "adjust", "abstain") and not decision.rejected
