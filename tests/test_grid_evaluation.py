"""Hypothesis A evaluation harness: folds, decisions, Holm, signal recovery, placebo combination."""

import numpy as np
import pandas as pd

from urban_resilience.grid.evaluation import (
    EventData,
    block_folds,
    combined_placebo_test,
    cross_event_predictions,
    decide,
    feature_groups,
    holm,
    morans_i,
    spatial_blocks,
    spearman,
    within_event_predictions,
)


def _event(seed, mobility_signal=1.0, n=1500):
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {
            "x_km": rng.uniform(0, 40, n),
            "y_km": rng.uniform(0, 40, n),
            "e_rain_total_mm": rng.uniform(0, 50, n),
            "b_pop_density": rng.lognormal(7, 1, n),
            "m_entropy_workday": rng.normal(0, 1, n),
            "m_log_volume": rng.normal(0, 1, n),
            "h_rain_response": rng.normal(0, 1, n),
            "m_valid_days": 50,
        },
        index=[f"u{i}" for i in range(n)],
    )
    y = 0.02 * frame["e_rain_total_mm"] + mobility_signal * frame["m_entropy_workday"] + rng.normal(0, 1, n)
    frame["excess_cumulative_loss"] = y
    frame["excess_drop"] = y / 10
    features = [c for c in frame.columns if c[:2] in ("e_", "b_", "m_", "h_")]
    return EventData(f"E{seed}", frame, features)


def test_feature_groups_split_and_exclusions():
    cols = [
        "e_rain_total_mm",
        "e_weekend",
        "b_pop_density",
        "m_log_volume",
        "m_valid_days",
        "h_rain_response",
        "h_rain_days",
    ]
    within = feature_groups(cols, cross_event=False)
    assert within["A"] == ["e_rain_total_mm", "b_pop_density"]
    assert within["A+M"] == ["e_rain_total_mm", "b_pop_density", "m_log_volume", "h_rain_response"]
    assert "e_weekend" in feature_groups(cols, cross_event=True)["A"]


def test_block_folds_keep_blocks_together_and_are_deterministic():
    data = _event(0)
    blocks = spatial_blocks(data.frame)
    folds = block_folds(blocks)
    assert (pd.Series(folds).groupby(blocks).nunique() == 1).all()
    assert (folds == block_folds(blocks)).all() and set(folds) == set(range(5))


def test_within_event_detects_planted_mobility_signal_and_not_absent_one():
    with_signal = _event(1, mobility_signal=1.0)
    preds = within_event_predictions(with_signal, "excess_cumulative_loss", "ridge")
    obs = with_signal.frame["excess_cumulative_loss"].to_numpy()
    assert spearman(preds["A+M"], obs) - spearman(preds["A"], obs) > 0.3
    without = _event(2, mobility_signal=0.0)
    preds0 = within_event_predictions(without, "excess_cumulative_loss", "ridge")
    obs0 = without.frame["excess_cumulative_loss"].to_numpy()
    assert abs(spearman(preds0["A+M"], obs0) - spearman(preds0["A"], obs0)) < 0.05


def test_cross_event_predictions_transfer_a_shared_signal():
    train, test = [_event(3), _event(4)], _event(5)
    preds = cross_event_predictions(train, test, "excess_cumulative_loss", "ridge")
    obs = test.frame["excess_cumulative_loss"].to_numpy()
    assert spearman(preds["A+M"], obs) > spearman(preds["A"], obs) + 0.3


def test_decision_rules_and_holm():
    assert decide(0.01, 0.2) == "supported"
    assert decide(-0.05, 0.01) == "not_supported"
    assert decide(-0.05, 0.1) == "inconclusive"
    adj = holm({"a": 0.01, "b": 0.02, "c": 0.5})
    assert adj["a"] == 0.03 and adj["b"] == 0.04 and adj["c"] == 0.5


def test_morans_i_sign():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 10, (800, 2))
    assert morans_i(xy[:, 0], xy) > 0.8  # smooth gradient: strong positive autocorrelation
    assert abs(morans_i(rng.normal(size=800), xy)) < 0.1


def test_combined_placebo_test_requires_beating_placebos():
    beats = [
        {
            "event_delta_rho": 0.2,
            "placebo_delta_rho": [0.0, 0.01, 0.02, 0.03, 0.05, 0.04, 0.0, 0.01, 0.02],
            "event_minus_placebo_mean": 0.18,
        }
        for _ in range(3)
    ]
    assert combined_placebo_test(beats)["decision"] == "supported"
    loses = [{"event_delta_rho": 0.1, "placebo_delta_rho": [0.15, 0.2, 0.12, 0.18], "event_minus_placebo_mean": -0.06}]
    assert combined_placebo_test(loses)["decision"] == "not_supported"
    assert combined_placebo_test([])["decision"] == "inconclusive"
