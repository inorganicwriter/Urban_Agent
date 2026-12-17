"""Placebo-calibrated recovery, response curves, coarser levels (addendum 13) and the survival table."""

import json

import numpy as np
import pandas as pd

from urban_resilience.grid.measurement import (
    by_district,
    coarsen,
    curve_summary,
    curve_test,
    measure_event,
    level_panel,
    measurement_inputs,
    run_measurement,
    share_test,
    survival_by_level,
)
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec
from urban_resilience.grid.survival import build_survival_table, to_markdown

TZ = "Asia/Shanghai"
ONSET = pd.Timestamp("2024-03-23 09:00", tz=TZ)
N = 16


def _panel(seed=0, affected=range(8), depth=0.6, slow=True):
    ts = pd.date_range("2024-02-10", periods=24 * 7 * 12, freq="h", tz=TZ)
    rng = np.random.default_rng(seed)
    daily = 200 + 120 * np.sin((ts.hour.to_numpy() - 6) / 24 * 2 * np.pi)
    vals = np.tile(daily[:, None], (1, N)) * (1 + 0.03 * rng.standard_normal((len(ts), N)))
    onset = ts.get_loc(ONSET)
    for i in affected:
        loss = np.zeros(len(ts))
        loss[onset : onset + 6] = depth
        after = np.arange(len(ts) - onset - 6)
        loss[onset + 6 :] = depth * np.exp(-after / (12.0 if slow else 1.0))
        vals[:, i] *= 1 - loss
    col, row = np.arange(N) % 4, np.arange(N) // 4
    cells = pd.DataFrame(
        {
            "longitude": 116 + 0.01 * col,
            "latitude": 40 + 0.01 * row,
            "x_km": col.astype(float),
            "y_km": row.astype(float),
            "col": col,
            "row": row,
            "district": np.where(col < 2, "BJ_A", "BJ_B"),
        },
        index=pd.Index([f"1000m_{c}_{r}" for c, r in zip(col, row)], name="unit_id"),
    )
    return GridPanel(ts, vals.astype(np.float32), np.ones(len(ts), bool), cells, 1000)


def _spec():
    return EventSpec("E", ONSET, ONSET + pd.Timedelta(hours=6), horizon_hours=48)


def test_coarsen_and_district_sum_exactly():
    panel = _panel()
    two = coarsen(panel, 2)
    assert two.values.shape[1] == 4 and two.scale_m == 2000
    assert np.allclose(two.values.sum(axis=1), np.asarray(panel.values, float).sum(axis=1), rtol=1e-5)
    assert set(two.cells["member_count"]) == {4}
    districts = by_district(panel)
    assert list(districts.cells.index) == ["BJ_A", "BJ_B"]
    assert np.allclose(districts.values.sum(axis=1), np.asarray(panel.values, float).sum(axis=1), rtol=1e-5)


def test_coarsen_keeps_missing_hours_strict():
    panel = _panel()
    values = np.asarray(panel.values).copy()
    values[5, 0] = np.nan
    panel = GridPanel(panel.timestamps, values, panel.valid_hour, panel.cells, 1000)
    two = coarsen(panel, 2)
    assert np.isnan(two.values[5]).sum() == 1


def test_share_test_flags_shift_beyond_placebos():
    rng = np.random.default_rng(0)
    stack = rng.standard_normal((10, 200))
    assert share_test(rng.standard_normal(200) + 5, stack)["identifiable"]
    assert not share_test(rng.standard_normal(200), stack)["identifiable"]
    # orientation: lower is worse for recovery level
    assert share_test(rng.standard_normal(200) - 5, stack, sign=-1.0)["identifiable"]


def test_curve_summary_reports_band_exceedance_and_recovery():
    placebos = np.random.default_rng(1).normal(0, 0.01, (12, 40))
    event = np.zeros(40)
    event[10:20] = 0.3
    out = curve_summary(event, placebos, pre_hours=5)
    assert out["hours_above_band"] == 10 and out["city_recovery_hour"] == 15 and not out["censored"]


def test_measure_event_identifies_slow_recovery():
    out = measure_event(_panel(), _spec(), exclude=[], with_loss=True)
    assert out["status"] == "ok" and out["placebos"] >= 3
    assert out["curve"]["hours_above_band"] > 0
    assert out["recovery"]["recovery_level"]["event"] > 0
    assert set(out["loss"]) >= {"shock_loss", "rel_shock_loss"}


def test_run_measurement_resumes_and_tabulates(tmp_path):
    spec = _spec()
    report = run_measurement(["E"], tmp_path, panel=_panel(), levels=("1x", "2x"), exclude=set(), specs={"E": spec})
    assert (tmp_path / "E" / "1x.json").is_file() and "curve_series" not in report["E"]["1x"]
    table = survival_by_level(report)
    assert {"level", "metric", "events", "identifiable"} <= set(table.columns)
    inputs = measurement_inputs(level_panel(_panel(), "2x"), spec, set())
    (tmp_path / "E" / "2x.json").write_text(json.dumps({"status": "reused", "inputs": inputs}), encoding="utf-8")
    again = run_measurement(["E"], tmp_path, panel=_panel(), levels=("1x", "2x"), exclude=set(), specs={"E": spec})
    assert again["E"]["2x"] == {"status": "reused"}  # same inputs: reused
    (tmp_path / "E" / "2x.json").write_text(json.dumps({"status": "stale", "inputs": "other"}), encoding="utf-8")
    fresh = run_measurement(["E"], tmp_path, panel=_panel(), levels=("1x", "2x"), exclude=set(), specs={"E": spec})
    assert fresh["E"]["2x"]["status"] == "ok"  # computed from other inputs: recomputed


def test_survival_table_marks_missing_inputs_pending(tmp_path):
    rows = build_survival_table(None, None, diagnostics=None)
    ids = [r["id"] for r in rows]
    assert ids[:3] == ["C1", "C2", "C4"] and {"R1", "R4", "S1", "C9"} <= set(ids)
    assert all(r["verdict"] == "pending" for r in rows if r["id"] in ("R1", "S1", "C8", "C9"))
    assert to_markdown(rows).startswith("| ID |")


def test_survival_table_reads_run_outputs(tmp_path):
    run = tmp_path / "run"
    (run / "hard_cases").mkdir(parents=True)
    e1 = {
        f"BJGRID_2024052{i}_RAIN|1000m": {
            "city_shock_loss_z": z,
            "shares": {
                "rel_shock_loss": {"event": ev, "placebo_p95": 0.1},
                "rebound_gain": {"event": 0.01, "placebo_p95": 0.1},
                "neighbour_gain": {"event": 0.01, "placebo_p95": 0.1},
            },
        }
        for i, (z, ev) in enumerate([(4.7, 0.15), (0.3, 0.05)])
    }
    (run / "e1.json").write_text(json.dumps(e1), encoding="utf-8")
    (run / "results.json").write_text(
        json.dumps({"e3_primary": {"delta_macro_f1": -0.05, "ci_low": -0.12, "ci_high": 0.01}}), encoding="utf-8"
    )
    hard = {
        "primary": {
            "decision": "inconclusive",
            "best_non_llm": "fixed_order",
            "mean_gain_difference": 0.01,
            "ci95": [-0.02, 0.03],
            "cases_both_kept": 900,
        }
    }
    (run / "hard_cases" / "report.json").write_text(json.dumps(hard), encoding="utf-8")
    manifest = {"status": "finished", "unresolved_errors": {}}
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = {r["id"]: r for r in build_survival_table(run, None, diagnostics=None)}
    assert rows["C1"]["verdict"] == "survives" and "4.70" in rows["C1"]["calibrated_evidence"]
    assert rows["C2"]["verdict"] == "survives"  # 1 of 2 events
    assert rows["C3"]["verdict"] == "does not survive"
    assert rows["C8"]["verdict"] == "inconclusive" and rows["C9"]["verdict"] == "inconclusive"

    # a run held open by LLM cases without an answer: its reports exist, but the verdicts are provisional
    manifest = {"status": "started", "unresolved_errors": {"e3/llm_agent_learned_estimate.jsonl": 3}}
    (run / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rows = {r["id"]: r for r in build_survival_table(run, None, diagnostics=None)}
    assert rows["C8"]["verdict"] == "provisional (started): inconclusive"
    assert "3 LLM cases without an answer" in rows["C8"]["calibrated_evidence"]
    assert rows["C1"]["verdict"] == "survives"  # E1 is computed before any LLM step


def test_curve_test_does_not_flag_an_ordinary_day():
    curves = np.random.default_rng(3).normal(0, 0.05, (21, 60))
    ordinary = curve_test(curves[0], curves[1:], pre_hours=10)
    assert ordinary["hours_above_band"] > 0 and ordinary["p_hours"] > 0.05  # hours above the band alone prove nothing
    shock = curves[0].copy()
    shock[10:40] += 1.0
    out = curve_test(shock, curves[1:], pre_hours=10)
    assert out["p_hours"] == out["p_area"] == 1 / 21


def test_survival_curve_row_needs_both_statistics(tmp_path):
    def curve(p_hours, p_area):
        return {"hours_above_band": 9, "placebo_hours": [1, 2], "p_hours": p_hours, "p_area": p_area}

    for p_hours, p_area, verdict in ((0.01, 0.01, "survives"), (0.4, 0.01, "inconclusive")):
        report = {f"BJGRID_2024052{i}_RAIN": {"1x": {"curve": curve(p_hours, p_area)}} for i in range(2)}
        (tmp_path / "summary.json").write_text(json.dumps(report), encoding="utf-8")
        rows = {r["id"]: r for r in build_survival_table(None, tmp_path, diagnostics=None)}
        assert rows["R4"]["verdict"] == verdict
        assert rows["S1"]["verdict"] == "no evidence of a gain"


def test_survival_table_summarises_c7_external_check(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    ext = {
        "saw_impact_records": ["llm_with_memory"],
        "events": {
            "BJGRID_20260516_RAIN": {
                "areas_with_record": 12,
                "policies": {
                    "fixed_order": {"rate_ratio": 2.91, "fisher_p": 0.0001, "saw_impact_records": False},
                    "learned_classifier": {"rate_ratio": 1.05, "fisher_p": 0.72, "saw_impact_records": False},
                    "llm_with_memory": {"rate_ratio": 3.50, "fisher_p": 0.0001, "saw_impact_records": True},
                },
            },
            "BJGRID_20260522_RAIN": {
                "areas_with_record": 18,
                "policies": {
                    "fixed_order": {"rate_ratio": 2.39, "fisher_p": 0.0002, "saw_impact_records": False},
                    "learned_classifier": {"rate_ratio": 0.95, "fisher_p": 0.85, "saw_impact_records": False},
                },
            },
        },
    }
    (run / "external_check.json").write_text(json.dumps(ext), encoding="utf-8")
    (run / "manifest.json").write_text(json.dumps({"status": "finished"}), encoding="utf-8")
    rows = {r["id"]: r for r in build_survival_table(run, None, diagnostics=None)}
    c7 = rows["C7"]
    assert "fixed_order: 2/2 events p<0.05 (RR 2.39..2.91)" in c7["calibrated_evidence"]
    assert "learned_classifier: 0/2 events p<0.05" in c7["calibrated_evidence"]
    assert "llm_with_memory [saw impacts]: 1/1 events p<0.05" in c7["calibrated_evidence"]
    assert c7["verdict"] == "partial (2/2 events, blind)"
