"""Regression tests for the fixes of 2026-12-15 (second round): LLM failures are scored, never dropped; host events
that share placebo days share a cross-validation fold; undefined bootstrap replicates do not lower the H-A p-value;
subagent transcripts are kept; atomic writes; static features on the full lattice; consistent naming."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from tests.test_grid_hard_cases import _case as unit_case
from tests.test_grid_mechanism_agent import _case as area_case
from urban_resilience.domain import SubagentSpec, ToolRegistry
from urban_resilience.fileio import atomic_path, write_text_atomic
from urban_resilience.grid import mechanism_agent
from urban_resilience.grid.agentic import LLMAgentPolicy, case_from_dict, case_to_dict, llm_decision_rows
from urban_resilience.grid.evaluation import event_groups, holm, one_sided_p
from urban_resilience.grid.injection import host_groups, learned_cross_validation, score
from urban_resilience.grid.mechanism_agent import (
    LLMMechanismPolicy,
    SingleShotMechanismPolicy,
    run_policy_batch,
    scored_records,
)
from urban_resilience.grid.test_run import CALIBRATION_EVENTS, unresolved_errors
from urban_resilience.llm.client import EnvironmentConfiguredLLMClient, LLMReplyError, MockLLMClient


# ------------------------------------------------------------------ item 1: a failed answer counts, it is not dropped
def test_unparseable_reply_is_a_rejection_of_the_mechanism_agent():
    client = MockLLMClient()
    client.enqueue_response("I think it is local exposure")  # not JSON
    d = LLMMechanismPolicy(client).diagnose(area_case())
    assert d.rejected and d.mechanism == "unidentifiable" and d.rejection == "unparseable_reply"
    assert "I think it is local exposure" in d.transcript[-1]["content"]  # the raw reply stays in the trace


def test_unparseable_reply_is_a_rejection_of_the_single_shot_and_hard_case_agents():
    client = MockLLMClient()
    client.enqueue_response("{broken")
    d = SingleShotMechanismPolicy(client).diagnose(area_case())
    assert d.rejected and d.rejection == "unparseable_reply"
    client.enqueue_response("")
    decision = LLMAgentPolicy(client).decide(unit_case())
    assert decision.rejected and decision.action == "keep" and decision.rejection == "unparseable_reply"


def test_provider_reply_without_json_raises_reply_error(monkeypatch):
    import io

    def fake_urlopen(req, timeout=None):
        body = {"choices": [{"message": {"content": "no json here"}, "finish_reason": "stop"}], "usage": {}}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setenv("URBAN_LLM_API_KEY", "test-key")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    with pytest.raises(LLMReplyError):
        EnvironmentConfiguredLLMClient().complete_json([{"role": "user", "content": "x"}])


def test_transport_errors_still_become_error_records_for_retry(tmp_path):
    client = MockLLMClient()  # empty queue: raises RuntimeError like a provider outage
    frame = run_policy_batch(["E"], lambda: LLMMechanismPolicy(client), tmp_path / "r.jsonl", case_source=lambda e, m: [area_case()])
    assert frame["error"].notna().all()
    assert unresolved_errors(tmp_path) == {"r.jsonl": 1}


def test_scored_records_count_unanswered_cases_as_failures():
    records = pd.DataFrame(
        [
            {"event_id": "P", "area_id": "a", "mechanism": "redistribution", "rejected": False, "error": None},
            {"event_id": "P", "area_id": "b", "mechanism": None, "rejected": None, "error": "RuntimeError: timeout"},
        ]
    )
    out = scored_records(records)
    assert list(out["mechanism"]) == ["redistribution", "unidentifiable"]
    assert out.loc[1, "rejection"] == "unresolved_error" and bool(out.loc[1, "rejected"])
    truth = pd.DataFrame(
        {
            "event_id": ["P", "P"],
            "area_id": ["a", "b"],
            "truth": ["redistribution", "redistribution"],
            "extra_loss": [0.2, 0.2],
            "city_factor": [0.0, 0.0],
        }
    )
    assert score(out, truth)["cases"] == 2 and score(out, truth)["accuracy"] == 0.5  # dropped, it would read 1.0


def test_hard_case_rows_keep_the_base_prediction_for_unanswered_cases():
    cases = {"E": [unit_case("u1"), unit_case("u2", base_pred=3.0), unit_case("u3", base_pred=4.0)]}
    llm = pd.DataFrame(
        [
            {"event_id": "E", "unit_id": "u1", "policy": "llm_agent", "action": "adjust", "value": 1.5, "error": None},
            {"event_id": "E", "unit_id": "u2", "policy": "llm_agent", "action": None, "value": None, "error": "Timeout"},
        ]
    )
    rows = {r["unit_id"]: r for r in llm_decision_rows(llm, cases)}
    assert rows["u1"]["action"] == "adjust" and rows["u1"]["value"] == 1.5
    assert rows["u2"]["action"] == "keep" and rows["u2"]["value"] == 3.0
    assert rows["u3"]["action"] == "keep" and rows["u3"]["value"] == 4.0  # no record at all


def test_unresolved_errors_use_the_latest_record(tmp_path):
    lines = [
        {"event_id": "E", "area_id": "a", "error": "Timeout"},
        {"event_id": "E", "area_id": "a", "error": None},  # retried successfully
        {"event_id": "E", "area_id": "b", "error": "HTTP 503"},
    ]
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "run.jsonl").write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    (tmp_path / "sub" / "run.transcripts.jsonl").write_text(json.dumps({"error": "x"}) + "\n", encoding="utf-8")
    assert unresolved_errors(tmp_path) == {"sub/run.jsonl": 1}


# ------------------------------------------------------------------ item 7: folds by host-event group
def test_event_groups_chain_events_at_most_ten_days_apart():
    onsets = {e: pd.Timestamp(d) for e, d in (("a", "2024-05-19"), ("b", "2024-05-24"), ("c", "2024-06-10"))}
    assert event_groups(onsets) == {"a": "group0", "b": "group0", "c": "group1"}


def test_calibration_host_events_that_share_placebo_days_share_a_fold():
    groups = host_groups(CALIBRATION_EVENTS)
    assert groups["BJGRID_20230908_RAIN"] == groups["BJGRID_20230917_RAIN"]
    assert groups["BJGRID_20240519_RAIN"] == groups["BJGRID_20240524_RAIN"]
    assert groups["BJGRID_20230908_RAIN"] != groups["BJGRID_20240519_RAIN"]


def test_learned_cross_validation_never_trains_on_the_held_out_group(tmp_path, monkeypatch):
    hosts = ["A", "B", "C"]
    rows, feats = [], []
    for host in hosts:
        for k in range(4):
            area = f"{host}{k}"
            rows.append({"event_id": f"{host}__s", "area_id": area, "truth": "redistribution", "host_event": host,
                         "extra_loss": 0.2, "city_factor": 0.0})
            feats.append({"event_id": f"{host}__s", "area_id": area, "f": float(k)})
    pd.DataFrame(rows).to_csv(tmp_path / "truth.csv", index=False)
    pd.DataFrame(feats).to_csv(tmp_path / "tool_features.csv.gz", index=False)
    seen = []

    class Fake:
        @classmethod
        def fit(cls, features, labels):
            seen.append(len(features))
            return cls()

        def predict(self, features):
            return np.array(["redistribution"] * len(features))

    monkeypatch.setattr(mechanism_agent, "LearnedMechanismPolicy", Fake)
    diagnoses, report = learned_cross_validation(tmp_path, groups={"A": "g0", "B": "g0", "C": "g1"})
    assert sorted(seen) == [4, 8]  # two folds (A+B held out together), never trained on the held-out group
    assert report["cases"] == 12 and len(diagnoses) == 12


# ------------------------------------------------------------------ H-A: undefined replicates
def test_one_sided_p_ignores_undefined_replicates():
    reps = np.array([0.1, -0.1, np.nan, np.nan])
    assert one_sided_p(reps) == 0.5  # counting the NaNs as "> 0" would give 0.25
    assert np.isnan(one_sided_p(np.array([np.nan, np.nan])))


def test_holm_keeps_nan_and_counts_it():
    adjusted = holm({"a": 0.01, "b": float("nan"), "c": 0.04})
    assert np.isnan(adjusted["b"])
    assert adjusted["a"] == pytest.approx(0.03) and adjusted["c"] == pytest.approx(0.08)


# ------------------------------------------------------------------ subagent transcripts
def test_subagent_transcripts_reach_the_trace_file(tmp_path):
    reg = ToolRegistry()
    reg.register_fn("ping", lambda ctx: {"ok": True})
    spec = SubagentSpec(name="checker", description="checks", system_prompt="child", tools=reg)
    client = MockLLMClient()
    for reply in (
        {"action": "call_tool", "tool": "checker"},
        {"action": "final", "mechanism": "unidentifiable", "evidence": []},  # child
        {"action": "final", "mechanism": "unidentifiable", "evidence": []},  # parent
    ):
        client.enqueue_response(reply)
    out = tmp_path / "llm.jsonl"
    run_policy_batch(
        ["E"], lambda: LLMMechanismPolicy(client, subagents=[spec]), out, case_source=lambda e, m: [area_case()]
    )
    trace = json.loads((tmp_path / "llm.transcripts.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert len(trace["subagents"]) == 1
    child = trace["subagents"][0]
    assert child["depth"] == 1 and child["parent_session_id"] == "E:a1" and child["messages"][0]["content"] == "child"


def test_default_mock_reply_follows_the_current_protocol():
    d = LLMMechanismPolicy(MockLLMClient(auto_fallback=True)).diagnose(area_case())
    assert d.mechanism == "unidentifiable" and not d.rejected
    decision = LLMAgentPolicy(MockLLMClient(auto_fallback=True)).decide(unit_case())
    assert decision.action == "keep" and not decision.rejected


# ------------------------------------------------------------------ naming, atomic writes, static features
def test_pred_sd_round_trips_and_old_case_files_load():
    case = unit_case(pred_sd=2.5)
    assert case_from_dict(case_to_dict(case)).pred_sd == 2.5
    old = case_to_dict(case)
    old["residual_sd"] = old.pop("pred_sd")
    assert case_from_dict(old).pred_sd == 2.5


def test_atomic_writes_leave_nothing_behind_on_failure(tmp_path):
    target = tmp_path / "file.json"
    write_text_atomic(target, "complete")
    with pytest.raises(RuntimeError):
        with atomic_path(target) as tmp:
            tmp.write_text("partial", encoding="utf-8")
            raise RuntimeError("interrupted")
    assert target.read_text(encoding="utf-8") == "complete"
    assert [p.name for p in tmp_path.iterdir()] == ["file.json"]


def test_download_refuses_a_truncated_body(tmp_path, monkeypatch):
    import io

    import prepare_beijing_data as cli

    class Response(io.BytesIO):
        headers = {"Content-Length": "10"}

    monkeypatch.setattr("urllib.request.urlopen", lambda req, timeout=None: Response(b"12345"))
    target = tmp_path / "x.tif"
    with pytest.raises(OSError, match="Incomplete download"):
        cli.download("https://example.invalid/x.tif", target)
    assert not target.exists() and not list(tmp_path.iterdir())


def test_static_cell_caches_are_built_on_the_full_lattice_and_checked(tmp_path, monkeypatch):
    from urban_resilience.grid import static_features as sf

    lattice = pd.DataFrame(
        {"longitude": [116.30, 116.31, 116.32], "latitude": [39.9, 39.9, 39.9], "col": [0, 1, 2], "row": [0, 0, 0]},
        index=pd.Index(["c0", "c1", "c2"]),
    )
    seen = []

    def per_cell(name):
        def compute(cells):
            seen.append(len(cells))
            return pd.DataFrame({name: np.arange(len(cells), dtype=float)}, index=cells.index)

        return compute

    monkeypatch.setattr(sf, "cell_static_features", per_cell("b_x"))
    monkeypatch.setattr("urban_resilience.grid.osm_features.cell_osm_features", per_cell("b_osm_x"))
    monkeypatch.setattr("urban_resilience.grid.euluc_features.ARCHIVE", tmp_path / "absent.zip")
    active = lattice.iloc[[1]]
    sf.static_features_for_panels(active, {}, cache=tmp_path / "static_cells.csv", lattice=lattice)
    assert seen == [3, 3]  # computed on all three lattice cells, not on the one active cell
    short = pd.DataFrame({"b_x": [0.0]}, index=pd.Index(["c0"], name="cell_id"))
    short.to_csv(tmp_path / "static_cells.csv")
    with pytest.raises(ValueError, match="full 500 m lattice"):
        sf.static_features_for_panels(active, {}, cache=tmp_path / "static_cells.csv", lattice=lattice)


def test_feature_poi_categories_only_cover_extracted_pois():
    pytest.importorskip("osmium")
    from urban_resilience.data.osm_pbf import poi_category
    from urban_resilience.grid.osm_features import _poi_category

    samples = [
        {"amenity": "restaurant"},
        {"shop": "bakery"},
        {"office": "company"},
        {"highway": "bus_stop"},
        {"railway": "station"},
        {"public_transport": "platform"},
        {"tourism": "museum"},
        {"leisure": "park"},
        {"railway": "subway_entrance"},
        {"amenity": "bench"},
    ]
    for tags in samples:
        if poi_category(tags) is None:
            continue  # not extracted: never reaches the features
        assert _poi_category(tags) is not None
    assert all(poi_category(t) is None for t in ({"tourism": "museum"}, {"leisure": "park"}, {"railway": "subway_entrance"}))
    assert _poi_category({"amenity": "restaurant", "tourism": "yes"}) == "amenity:restaurant"


# ------------------------------------------------------------------ event screening and unit placement (2026-12-16)
def test_one_storm_linked_by_light_rain_is_one_event():
    from urban_resilience.grid.events import screen_rain_events

    idx = pd.date_range("2026-07-01", periods=24 * 4, freq="h", tz="Asia/Shanghai")
    rain = pd.Series(0.0, index=idx)
    rain["2026-07-01 12:00":"2026-07-01 23:00"] = 2.0  # wet day
    rain["2026-07-02 00:00":"2026-07-02 23:00"] = 0.35  # continuous light rain, below the wet-day rule
    rain["2026-07-03 00:00":"2026-07-03 08:00"] = 2.0  # wet day
    events = screen_rain_events(rain, rain.resample("D").sum())
    assert [e.event_id for e in events] == ["BJGRID_20260701_RAIN"]
    assert events[0].shock_end == pd.Timestamp("2026-07-03 09:00", tz="Asia/Shanghai")
    assert events[0].notes["merged_groups"] == 2


def test_event_ids_stay_unique_for_distinct_events_on_one_date():
    from urban_resilience.grid.events import _name_events
    from urban_resilience.grid.response import EventSpec

    tz = "Asia/Shanghai"
    first = EventSpec("", pd.Timestamp("2026-07-01 02:00", tz=tz), pd.Timestamp("2026-07-01 06:00", tz=tz))
    second = EventSpec("", pd.Timestamp("2026-07-01 20:00", tz=tz), pd.Timestamp("2026-07-02 04:00", tz=tz))
    assert [e.event_id for e in _name_events([first, second])] == ["BJGRID_20260701_RAIN", "BJGRID_20260701_RAIN_2"]


def test_registry_with_a_duplicate_event_id_is_refused(tmp_path):
    from urban_resilience.grid.targets import load_grid_events

    record = {"event_id": "E", "onset": "2026-07-01T12:00:00+08:00", "shock_end": "2026-07-01T18:00:00+08:00",
              "flags": {"eligible": True}}
    (tmp_path / "r.json").write_text(json.dumps({"events": [record, record]}), encoding="utf-8")
    with pytest.raises(ValueError, match="more than once"):
        load_grid_events(tmp_path / "r.json")


# ------------------------------------------------------------------ record/replay, sample sizes, stale stacks
def test_recording_client_keeps_the_real_timeout_redacts_and_replays_past_a_torn_line(tmp_path):
    from urban_resilience.llm.replay import CachingLLMClient, ReplayLLMClient

    seen = {}

    class Underlying:
        model = "m"

        def complete_json(self, messages, schema=None, model=None, temperature=0.0, max_tokens=2048, timeout=None):
            seen["timeout"] = timeout
            return {"action": "final", "mechanism": "unidentifiable", "rationale": "key sk-abcdefghijklmnop"}

    cache = tmp_path / "cache.jsonl"
    client = CachingLLMClient(Underlying(), cache)
    messages = [{"role": "user", "content": "x"}]
    client.complete_json(messages)
    assert seen["timeout"] is None  # the underlying client keeps its own default (120 s for the real client)
    text = cache.read_text(encoding="utf-8")
    assert "sk-abc" not in text and "[redacted]" in text
    with cache.open("a", encoding="utf-8") as fh:
        fh.write('{"request_hash": "torn')  # an interrupted recording
    replay = ReplayLLMClient(cache)
    assert replay.complete_json(messages)["mechanism"] == "unidentifiable"


def test_the_test_run_refuses_unregistered_sample_sizes():
    from urban_resilience.data import CityDataBundle
    from urban_resilience.grid.response import EventSpec
    from urban_resilience.grid.test_run import run_test

    class Events:
        def load_events(self, eligible_only=True):
            tz = "Asia/Shanghai"
            return [EventSpec("T", pd.Timestamp("2026-07-01 12:00", tz=tz), pd.Timestamp("2026-07-01 18:00", tz=tz))]

    bundle = CityDataBundle("t", None, None, None, None, Events(), None, calibration_events=())
    with pytest.raises(ValueError, match="per_stratum=40"):
        run_test(lambda: None, per_stratum=20, bundle=bundle)
    with pytest.raises(ValueError, match="memory_areas=150"):
        run_test(lambda: None, memory_areas=10, bundle=bundle)


def test_a_failed_placebo_test_removes_the_stale_placebo_stack(tmp_path):
    from tests.test_grid_response import _panel as response_panel, _spec as response_spec
    from urban_resilience.grid.targets import build_event_targets

    directory = tmp_path / "E" / "500m"
    directory.mkdir(parents=True)
    (directory / "placebo_metrics.npz").write_bytes(b"stale")
    (directory / "placebo_metrics_peak.npz").write_bytes(b"stale")
    build_event_targets({500: response_panel()}, [response_spec()], [], tmp_path, max_placebo_weeks=0,
                        calendar_exclusions=[])
    assert not (directory / "placebo_metrics.npz").exists()
    assert not (directory / "placebo_metrics_peak.npz").exists()
    assert (directory / "units.csv").is_file()
