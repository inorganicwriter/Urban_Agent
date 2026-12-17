"""Text evidence (warnings, impact records), the offline LLM stand-in, the external check and run-test guards."""

import numpy as np
import pandas as pd
import pytest

from urban_resilience.grid.mechanism_agent import (
    AreaCase,
    EvidenceLedger,
    FixedMechanismPolicy,
    LLMMechanismPolicy,
)
from urban_resilience.grid.text_evidence import (
    TextEvidence,
    district_code,
    load_impacts,
    load_warnings,
    to_gcj02,
)
from urban_resilience.grid.test_run import ScriptedRuleClient, estimate_llm_cases, external_check

TZ = "Asia/Shanghai"
ONSET = pd.Timestamp("2024-05-24 23:00", tz=TZ)


def _write(tmp_path):
    warnings = pd.DataFrame(
        {
            "warning_id": ["w1", "w2", "w3", "w4"],
            "issue_time": ["2024-05-24 16:00", "2024-05-24 20:00", "2024-05-25 02:00", "2024-05-20 08:00"],
            "expire_or_cancel_time": ["2024-05-25 20:00", "", "", "2024-05-21 08:00"],
            "hazard_type": ["暴雨", "暴雨", "暴雨", "大风"],
            "severity_level": ["黄色", "橙色", "红色", "蓝色"],
            "scope_level": ["市级", "区级", "区级", "区级"],
            "affected_districts": ["", "海淀区、朝阳区", "海淀区", "海淀区"],
            "raw_text": ["全市黄色预警。" * 3, "海淀、朝阳橙色预警", "灾后才发布的红色预警", "早已解除的预警"],
        }
    )
    impacts = pd.DataFrame(
        {
            "event_date": ["2024-05-25"] * 3,
            "report_time": ["2024-05-25 03:00", "2024-05-25 05:00", "2024-06-30 05:00"],
            "district": ["海淀区", "海淀区", "海淀区"],
            "location_name": ["某下凹桥", "某路口", "很久以后"],
            "lon": [116.30, 116.30, 116.30],
            "lat": [39.95, 39.95, 39.95],
            "crs": ["GCJ-02", "WGS-84", "GCJ-02"],
            "impact_type": ["积水", "断路", "积水"],
            "water_depth_cm": [30, None, 10],
        }
    )
    wp, ip = tmp_path / "warnings.csv", tmp_path / "impacts.csv"
    warnings.to_csv(wp, index=False, encoding="utf-8-sig")
    impacts.to_csv(ip, index=False, encoding="utf-8-sig")
    return wp, ip


def test_district_names_and_coordinates():
    assert district_code("海淀区") == district_code("海淀") == district_code("BJ_haidian") == "BJ_HAIDIAN"
    assert district_code("全市") == "ALL" and district_code("纽约") is None and district_code(None) is None
    lon, lat = to_gcj02([116.3, 116.3, np.nan], [39.9, 39.9, np.nan], ["WGS-84", "GCJ-02", "unknown"])
    assert 0.004 < lon[0] - 116.3 < 0.008 and lon[1] == 116.3 and np.isnan(lon[2])  # ~0.5 km offset in Beijing
    with pytest.raises(ValueError, match="unknown system"):  # a located record is never given a guessed system
        to_gcj02([116.3], [39.9], ["unknown"])


def test_warnings_only_before_onset_and_for_the_district(tmp_path):
    wp, ip = _write(tmp_path)
    text = TextEvidence.load(wp, ip)
    assert text.connected and text.sources["warnings_sha256"]
    haidian = text.warnings_before(ONSET, "BJ_HAIDIAN")
    assert list(haidian["warning_id"]) == ["w2", "w1"]  # issued after onset (w3) or cancelled before (w4) drop out
    assert list(text.warnings_before(ONSET, "BJ_MIYUN")["warning_id"]) == ["w1"]  # citywide warning only
    ctx = text.context_for_area(ONSET, "BJ_HAIDIAN")
    assert ctx["warnings_before_onset"] == 2.0 and ctx["max_warning_level"] == 3.0 and "橙色" in ctx["warning_text"]
    assert "灾后才发布" not in ctx["warning_text"]
    assert len(load_warnings(wp)) == 4 and load_warnings(tmp_path / "missing.csv").empty


def test_impacts_matched_to_areas_within_window(tmp_path):
    wp, ip = _write(tmp_path)
    text = TextEvidence.load(wp, ip)
    cells = pd.DataFrame(
        {"longitude": [116.30, 116.50], "latitude": [39.95, 39.95], "district": ["BJ_HAIDIAN"] * 2},
        index=pd.Index(["near", "far"], name="unit_id"),
    )
    matched = text.impacts_by_area(ONSET, ONSET + pd.Timedelta(hours=66), cells)
    assert list(matched["area_id"]) == ["near", "near"]  # the WGS-84 record lands ~0.5 km away, still within 1.5 km
    contexts = text.contexts(ONSET, ONSET + pd.Timedelta(hours=66), cells, include_impacts=True)
    assert contexts["near"]["impact_records"] == 2.0 and contexts["near"]["max_water_depth_cm"] == 30.0
    assert contexts["far"]["impact_records"] == 0.0
    assert "impact_records" not in text.contexts(ONSET, ONSET, cells, include_impacts=False)["near"]
    assert len(load_impacts(ip)) == 3


def test_event_context_tool_shows_text_and_scripted_client_matches_rules():
    base = {
        "identifiable": True,
        "supported_share": 1.0,
        "expected_mean": 500.0,
        "shock_loss": 0.3,
        "std_excess_shock_loss": 3.0,
        "excess_rel_shock_loss": 0.2,
        "rel_shock_loss_z": 3.0,
        "e_rain_total_mm": 40.0,
        "neighbour_absorption": 0.1,
        "neighbour_gain": 0.02,
        "neighbour_gain_z": 3.0,
        "rebound_ratio": 0.1,
        "rebound_gain": 0.02,
        "rebound_gain_z": 3.0,
    }
    ctx = {
        "city_rain_total_mm": 20.0,
        "placebos": 8,
        "city_shock_loss_z": 3.0,
        "city_shock_loss": 0.1,
        "warning_text": "海淀橙色预警",
    }
    case = AreaCase("a1", "E", base, ctx)
    assert EvidenceLedger(case).call("event_context")[1]["warning_text"] == "海淀橙色预警"
    client = ScriptedRuleClient()
    for evidence in ({}, {"rel_shock_loss_z": 1.0}, {"rebound_ratio": 0.8}, {"e_rain_total_mm": np.nan}):
        c = AreaCase("a1", "E", {**base, **evidence}, ctx)
        d = LLMMechanismPolicy(client).diagnose(c)
        assert not d.rejected and d.mechanism == FixedMechanismPolicy().diagnose(c).mechanism
    assert client.token_usage["total_tokens"] > 0


def fake_bundle(specs, cells=None, calibration_events=()):
    """A data bundle with the given registered events and a panel holding only ``cells``."""
    from urban_resilience.data import CityDataBundle

    class Events:
        def load_events(self, eligible_only=True):
            return list(specs)

    class Mobility:
        def load_panel(self, panel_name="1000m"):
            return type("P", (), {"cells": cells})()

        def available_panels(self):
            return ["1000m"]

    return CityDataBundle("test", Mobility(), None, None, None, Events(), None, calibration_events)


def test_external_check_tables(tmp_path):
    wp, ip = _write(tmp_path)
    text = TextEvidence.load(wp, ip)

    class Spec:
        event_id, onset, shock_end, horizon_hours = "E", ONSET, ONSET + pd.Timedelta(hours=18), 48

    cells = pd.DataFrame(
        {"longitude": [116.30, 116.50, 116.70], "latitude": [39.95] * 3},
        index=pd.Index(["a", "b", "c"], name="unit_id"),
    )
    diag = pd.DataFrame(
        {
            "event_id": "E",
            "area_id": ["a", "b", "c"],
            "error": None,
            "mechanism": ["local_exposure_loss", "citywide_avoidance", "functional_sensitivity_loss"],
        }
    )
    out = external_check(["E"], {"fixed_order": diag}, text, saw_impacts=(), bundle=fake_bundle([Spec()], cells))
    res = out["events"]["E"]
    assert res["areas_with_record"] == 1
    assert res["policies"]["fixed_order"]["table"] == [[1, 0], [1, 1]]
    assert res["policies"]["fixed_order"]["share_with_record"] == 1.0
    assert res["policies"]["fixed_order"]["rate_ratio"] == 2.0
    assert external_check(["E"], {}, TextEvidence())["status"] == "impact ledger not connected"


def test_estimate_counts_cases():
    est = estimate_llm_cases(n_events=3, per_stratum=40, n_variants=2, memory_areas=150)
    assert est["e3_e4_cases"] == 3 * 6 * 40 * 3 and est["real_event_cases"] == 900
    assert est["approx_tokens"] == est["total_cases"] * 7400


def test_calibration_config_excludes_test_events():
    from urban_resilience.grid.evaluation import calibration_config
    from urban_resilience.grid.response import EventSpec
    from urban_resilience.grid.test_run import CALIBRATION_EVENTS

    fake_events = [
        EventSpec(CALIBRATION_EVENTS[0], pd.Timestamp("2023-09-08 17:00+08:00"), pd.Timestamp("2023-09-09 22:00+08:00")),
        EventSpec("BJGRID_20260516_RAIN", pd.Timestamp("2026-05-16 08:00+08:00"), pd.Timestamp("2026-05-17 18:00+08:00")),
    ]
    cfg = calibration_config(panel="1000m", bundle=fake_bundle(fake_events, calibration_events=CALIBRATION_EVENTS))
    assert cfg.eval_events == [CALIBRATION_EVENTS[0]]
    assert cfg.train_events == [CALIBRATION_EVENTS[0]]


def test_impacts_in_window_accepts_naive_spec(tmp_path):
    from urban_resilience.grid.response import EventSpec
    from urban_resilience.grid.test_run import impacts_in_window

    impacts = tmp_path / "impacts.csv"
    impacts.write_text(
        "report_time,lon,lat,crs,impact_type,location_name\n"
        "2026-05-16 12:00:00,116.4,39.9,GCJ-02,waterlogging,Bridge A\n",
        encoding="utf-8",
    )
    text = TextEvidence.load(warnings_path=tmp_path / "missing.csv", impacts_path=impacts)
    naive_spec = EventSpec("E", pd.Timestamp("2026-05-16 08:00:00"), pd.Timestamp("2026-05-16 20:00:00"))
    assert impacts_in_window(naive_spec, text) is True


def test_summarise_batch_counts_duplicate_tool_calls():
    from urban_resilience.grid.mechanism_agent import summarise_batch

    df = pd.DataFrame(
        [
            {
                "event_id": "E1",
                "area_id": "A1",
                "mechanism": "local_exposure_loss",
                "tools": ["data_quality", "loss_profile", "loss_profile"],
                "n_tools": 3,
                "rejected": False,
                "tokens": {"total_tokens": 100},
                "seconds": 0.5,
                "error": None,
            },
            {
                "event_id": "E1",
                "area_id": "A2",
                "mechanism": "citywide_avoidance",
                "tools": ["data_quality", "loss_profile"],
                "n_tools": 2,
                "rejected": False,
                "tokens": {"total_tokens": 80},
                "seconds": 0.4,
                "error": None,
            },
        ]
    )
    summary = summarise_batch(df)
    assert summary["duplicate_tool_calls"] == 1
    assert summary["cases_with_duplicate_tools"] == 1


# --------------------------------------------------------------------------------------------------------------------
# ledger parsing (2026-12-16): no time, coordinate or level is lost or guessed silently
# --------------------------------------------------------------------------------------------------------------------


def test_warning_times_with_and_without_offsets_all_parse(tmp_path):
    from urban_resilience.grid.text_evidence import load_warnings

    path = tmp_path / "warnings.csv"
    path.write_text(
        "issue_time,affected_districts,severity_level,raw_text\n"
        "2026-07-01 10:00,海淀区,暴雨蓝色,a\n"
        "2026-07-01T11:00:00+08:00,朝阳,暴雨黄色,b\n"
        "2026-07-01T03:00:00Z,全市,3,c\n",
        encoding="utf-8",
    )
    w = load_warnings(path)
    assert list(w["issue_time"].dt.hour) == [10, 11, 11]  # the UTC time is 11:00 local
    assert list(w["level"]) == [1.0, 2.0, 3.0]


def test_warning_levels_from_colours_numbers_and_grades():
    from urban_resilience.grid.text_evidence import warning_level

    assert [warning_level(v) for v in ("暴雨红色预警", "Orange", "2", "Ⅳ级", "iii级", "rain", "")] == [4, 3, 2, 1, 2, 0, 0]


def test_impact_coordinates_need_a_known_system(tmp_path):
    from urban_resilience.grid.text_evidence import load_impacts

    head = "event_date,report_time,district,lon,lat"
    (tmp_path / "no_crs.csv").write_text(f"{head},impact_type\n2026-07-01,2026-07-01 15:00,海淀,116.3,39.98,积水\n",
                                         encoding="utf-8")
    with pytest.raises(ValueError, match="needs a crs column"):
        load_impacts(tmp_path / "no_crs.csv")
    (tmp_path / "odd.csv").write_text(f"{head},crs\n2026-07-01,2026-07-01 15:00,海淀,116.3,39.98,CGCS2000\n",
                                      encoding="utf-8")
    with pytest.raises(ValueError, match="unknown system"):
        load_impacts(tmp_path / "odd.csv")
    rows = [
        "2026-07-01,2026-07-01 15:00,海淀,116.3,39.98,WGS 84",
        "2026-07-01,2026-07-01 15:00,海淀,116.3,39.98,gcj-02",
        "2026-07-01,2026-07-01 15:00,海淀,116.3,39.98,bd-09ll",
        "2026-07-01,2026-07-01 15:00,海淀,,,",  # no coordinates: no system needed, no area match
    ]
    (tmp_path / "ok.csv").write_text("\n".join([f"{head},crs", *rows]) + "\n", encoding="utf-8")
    i = load_impacts(tmp_path / "ok.csv")
    assert i["lon_gcj"].iloc[1] == 116.3 and i["lon_gcj"].iloc[0] > 116.3 > i["lon_gcj"].iloc[2]
    assert np.isnan(i["lon_gcj"].iloc[3])
