"""Semi-synthetic mechanism test: injection conserves persons, truth follows the design, the pipeline recovers it."""

import numpy as np
import pandas as pd

from urban_resilience.grid.injection import (
    host_windows,
    inject,
    paired_bootstrap,
    score,
    semi_synthetic_cases,
)
from urban_resilience.grid.mechanism_agent import FixedMechanismPolicy
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec, placebo_test, compute_response

TZ = "Asia/Shanghai"
ONSET = pd.Timestamp("2024-03-23 09:00", tz=TZ)  # a Saturday, mid-panel
N_SIDE = 6


def _panel(noise=0.02, seed=0):
    ts = pd.date_range("2024-01-06", periods=24 * 7 * 22, freq="h", tz=TZ)
    rng = np.random.default_rng(seed)
    n = N_SIDE * N_SIDE
    daily = 200 + 120 * np.sin((ts.hour.to_numpy() - 6) / 24 * 2 * np.pi)
    vals = np.tile(daily[:, None], (1, n)) * (1 + noise * rng.standard_normal((len(ts), n)))
    cells = pd.DataFrame(
        {"x_km": np.repeat(np.arange(N_SIDE), N_SIDE) * 1.0, "y_km": np.tile(np.arange(N_SIDE), N_SIDE) * 1.0},
        index=pd.Index([f"a{i}" for i in range(n)], name="unit_id"),
    )
    return GridPanel(ts, vals.astype(np.float32), np.ones(len(ts), bool), cells, scale_m=2000)


def _spec():
    return EventSpec("E", ONSET, ONSET + pd.Timedelta(hours=6), horizon_hours=48)


def _features(panel):
    rain = np.where(np.arange(len(panel.unit_ids)) % 2 == 0, 30.0, 10.0)  # ratio 1.5 or 0.5 to the city mean
    return pd.DataFrame({"e_rain_total_mm": rain}, index=pd.Index(panel.unit_ids, name="unit_id"))


def test_host_windows_match_placebo_test():
    panel, spec = _panel(), _spec()
    hosts = host_windows(panel, spec, [])
    event = compute_response(panel, spec)
    assert len(hosts.results) == len(placebo_test(panel, spec, event, exclude_dates=[])["placebo_onsets"]) >= 5


def test_injection_conserves_and_labels():
    panel = _panel(noise=0.0)
    hosts = host_windows(panel, _spec(), [])
    base = hosts.results[0]
    ratio = _features(panel)["e_rain_total_mm"].to_numpy() / 20.0
    onset, end = base.spec.pre_hours, base.spec.pre_hours + base.spec.shock_hours
    observed, truth = inject(
        base,
        panel.cells,
        ratio,
        0.1,
        np.random.default_rng(0),
        treated_share=0.3,
        extra_loss=(0.4,),
        kinds=("redistribution", "postponement", "local"),
    )
    original = base.observed
    lost = 0.4 * original[onset:end][:, truth["kind"].to_numpy() != ""].sum()
    shock_change = observed[onset:end].sum() - 0.9 * original[onset:end].sum()
    redistributed = truth.loc[truth["kind"] == "redistribution", "shift_share"].to_numpy()
    assert shock_change < 0 and -shock_change <= lost + 1e-6  # some lost persons moved to neighbours
    assert np.allclose(observed[:onset], original[:onset])  # nothing before the shock changes
    post = slice(end, end + 24)
    assert observed[post].sum() > original[post].sum()  # postponed persons come back after the shock
    assert set(truth.loc[truth["kind"] == "local", "truth"]) <= {"local_exposure_loss", "functional_sensitivity_loss"}
    local = truth[truth["kind"] == "local"]
    assert (
        local["truth"] == np.where(local["rain_ratio"] >= 1.2, "local_exposure_loss", "functional_sensitivity_loss")
    ).all()
    untouched = truth[(truth["kind"] == "") & (truth["truth"] != "receiver")]
    assert (untouched["truth"] == "citywide_avoidance").all()
    assert (truth["truth"] == "receiver").any() and len(redistributed) > 0


def test_pipeline_recovers_large_injected_local_losses():
    panel = _panel(noise=0.02)
    hosts = host_windows(panel, _spec(), [])
    cases, truth = semi_synthetic_cases(
        hosts,
        _features(panel),
        city_factors=(0.0,),
        windows=[0, 1],
        extra_loss=(0.4,),
        kinds=("local",),
        treated_share=0.3,
    )
    assert set(cases) == {"E__synthetic00", "E__synthetic01"} and set(truth["event_id"]) == set(cases)
    policy = FixedMechanismPolicy()
    diagnoses = pd.DataFrame(
        [
            {"event_id": c.event_id, "area_id": c.area_id, "mechanism": policy.diagnose(c).mechanism}
            for rows in cases.values()
            for c in rows
        ]
    )
    result = score(diagnoses, truth)
    assert result["recall"]["local_exposure_loss"] >= 0.8 and result["recall"]["functional_sensitivity_loss"] >= 0.8
    assert result["recall"]["no_notable_effect"] >= 0.8 and result["false_alarm_rate"] <= 0.2
    same = paired_bootstrap(diagnoses, diagnoses, truth, n_boot=50)
    assert same["delta_macro_f1"] == 0.0 and same["ci_low"] == same["ci_high"] == 0.0


def test_score_counts_abstention_as_wrong():
    truth = pd.DataFrame(
        {
            "event_id": "S",
            "area_id": ["a", "b", "c", "d"],
            "extra_loss": [0.2, 0.2, 0.0, 0.0],
            "city_factor": 0.0,
            "truth": ["local_exposure_loss", "postponement", "no_notable_effect", "receiver"],
        }
    )
    diag = pd.DataFrame(
        {
            "event_id": "S",
            "area_id": ["a", "b", "c", "d"],
            "mechanism": ["local_exposure_loss", "unidentifiable", "citywide_avoidance", "redistribution"],
        }
    )
    s = score(diag, truth)
    assert s["cases"] == 3 and np.isclose(s["accuracy"], 1 / 3) and np.isclose(s["coverage"], 2 / 3)
    assert s["false_alarm_rate"] == 1.0 and s["selective_accuracy"] == 0.5


def test_learned_classifier_trains_on_tool_outputs():
    from urban_resilience.grid.mechanism_agent import LearnedMechanismPolicy, tool_features

    panel = _panel(noise=0.02)
    hosts = host_windows(panel, _spec(), [])
    cases, truth = semi_synthetic_cases(
        hosts, _features(panel), city_factors=(0.0,), windows=[0, 1, 2], extra_loss=(0.4,), kinds=("local",)
    )
    flat = [c for rows in cases.values() for c in rows]
    feats = pd.DataFrame([{"event_id": c.event_id, "area_id": c.area_id, **tool_features(c)} for c in flat])
    assert "loss_profile.std_excess_shock_loss" in feats and "data_quality.identifiable" in feats
    data = feats.merge(truth[["event_id", "area_id", "truth"]], on=["event_id", "area_id"])
    data = data[data["truth"] != "not_scored"]
    columns = [c for c in feats.columns if c not in ("event_id", "area_id")]
    policy = LearnedMechanismPolicy.fit(data[columns], data["truth"])
    d = policy.diagnose(flat[0])
    assert d.mechanism in set(data["truth"]) and len(d.tools_called) == 8
