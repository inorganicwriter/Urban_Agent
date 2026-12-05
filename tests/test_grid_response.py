"""Per-unit event response targets and placebo tests on synthetic panels with known effects."""

import numpy as np
import pandas as pd
import pytest

from urban_resilience.grid.baseline import counterfactual_baseline
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec, compute_response, placebo_specs, placebo_test

TZ = "Asia/Shanghai"
ONSET = pd.Timestamp("2024-03-23 09:00", tz=TZ)  # a Saturday, 6 weeks into the panel
SHOCK_HOURS = 6
TAU = 4.0


def _cells(n):
    return pd.DataFrame(
        {
            "longitude": np.linspace(116, 116.1, n),
            "latitude": 40.0,
            "x_km": np.arange(n),
            "y_km": 0.0,
            "col": np.arange(n),
            "row": 0,
        },
        index=pd.Index([f"c{i}" for i in range(n)], name="unit_id"),
    )


def _panel(noise=0.02, seed=0, affected=(0, 1)):
    ts = pd.date_range("2024-02-10", periods=24 * 7 * 12, freq="h", tz=TZ)
    rng = np.random.default_rng(seed)
    daily = 100 + 60 * np.sin((ts.hour.to_numpy() - 6) / 24 * 2 * np.pi)
    vals = np.tile(daily[:, None], (1, 6)) * (1 + noise * rng.standard_normal((len(ts), 6)))
    vals[:, 5] = 1.0  # low-volume unit: unsupported
    onset = ts.get_loc(ONSET)
    for i in affected:
        loss = np.zeros(len(ts))
        loss[onset : onset + SHOCK_HOURS] = 0.5
        after = np.arange(len(ts) - onset - SHOCK_HOURS)
        loss[onset + SHOCK_HOURS :] = 0.5 * np.exp(-after / TAU)
        vals[:, i] *= 1 - loss
    return GridPanel(ts, vals.astype(np.float32), np.ones(len(ts), bool), _cells(6))


def _spec():
    return EventSpec("E", ONSET, ONSET + pd.Timedelta(hours=SHOCK_HOURS), horizon_hours=48)


def test_counterfactual_baseline_ignores_event_days():
    panel = _panel(noise=0.0)
    end = ONSET + pd.Timedelta(hours=SHOCK_HOURS + 48)
    base = counterfactual_baseline(panel, ONSET, end, weeks_before=4, weeks_after=4)
    clean = counterfactual_baseline(_panel(noise=0.0, affected=()), ONSET, end, weeks_before=4, weeks_after=4)
    assert np.allclose(base.profile[:, :5], clean.profile[:, :5])


def test_response_recovers_known_drop_loss_and_recovery():
    panel = _panel(noise=0.0)
    res = compute_response(panel, _spec(), min_expected=5.0)
    m = res.metrics
    assert m.loc[["c0", "c1"], "drop"].between(0.45, 0.51).all()
    assert m.loc[["c2", "c3", "c4"], "drop"].abs().max() < 1e-6
    expected_area = 0.5 * SHOCK_HOURS + 0.5 * TAU  # shock plateau + integral of the exponential tail
    assert m.loc["c0", "cumulative_loss"] == pytest.approx(expected_area, rel=0.1)
    # deficit falls below 5% when 0.5*exp(-t/4) <= 0.05, i.e. ~9.2 h after the shock ends
    assert m.loc["c0", "recovery_hours"] == pytest.approx(SHOCK_HOURS + 9.2, abs=2.5)
    assert not m.loc["c0", "recovery_censored"]
    assert m.loc["c0", "recovery_level"] == pytest.approx(1.0, abs=0.01)
    assert m.loc["c0", "tau"] == pytest.approx(TAU, rel=0.35)
    assert not m.loc["c5", "identifiable"] and np.isnan(m.loc["c5", "drop"])
    # Relative curve: the affected units stand out from the citywide median (3 of 5 supported units unaffected)
    assert m.loc["c0", "rel_drop"] > 0.4 and abs(m.loc["c2", "rel_drop"]) < 1e-6
    assert res.deficit.shape == (24 + SHOCK_HOURS + 48, 6)


def test_placebos_avoid_event_and_excluded_dates():
    panel = _panel()
    excluded = {pd.Timestamp("2024-03-16").date()}
    weekly = placebo_specs(panel, _spec(), excluded, max_weeks=10, mode="same_weekday")
    assert ONSET not in {s.onset for s in weekly}
    assert all((s.onset - ONSET) % pd.Timedelta(weeks=1) == pd.Timedelta(0) for s in weekly)
    daytype = placebo_specs(panel, _spec(), excluded, max_weeks=10)
    assert len(daytype) > len(weekly)
    assert all(s.onset.dayofweek >= 5 for s in daytype)  # event is on a Saturday -> weekend placebos only
    event_days = set(_spec().window(TZ).date)
    for group in (weekly, daytype):
        assert not any(pd.Timestamp("2024-03-16").date() in set(s.window(TZ).date) for s in group)
        assert not any(set(s.window(TZ).date) & event_days for s in group)


def test_placebo_test_separates_affected_from_unaffected_units():
    panel = _panel(noise=0.03, seed=1)
    event = compute_response(panel, _spec())
    summary = placebo_test(panel, _spec(), event, exclude_dates=[], max_weeks=4)
    assert summary["status"] == "ok" and len(summary["placebo_onsets"]) >= 3
    per_unit = summary["per_unit"]
    assert (per_unit.loc[["c0", "c1"], "drop_z"] > 5).all()
    assert (per_unit.loc[["c2", "c3", "c4"], "drop_z"].abs() < 4).all()
    assert per_unit.loc["c0", "drop_p"] == pytest.approx(1 / (1 + len(summary["placebo_onsets"])))
    assert summary["drop_share_z2_event"] == pytest.approx(2 / 5)  # 2 of 5 supported units
    assert max(summary["drop_share_z2_placebo"]) < summary["drop_share_z2_event"]


def test_screen_rain_events_uses_weather_only_and_merges_wet_days():
    from urban_resilience.grid.events import screen_rain_events

    hours = pd.date_range("2024-05-01", periods=24 * 10, freq="h", tz=TZ)
    rain = pd.Series(0.0, index=hours)
    rain.loc["2024-05-03 08:00":"2024-05-03 19:00"] = 1.5  # 18 mm city-mean -> event
    rain.loc["2024-05-07 22:00":"2024-05-08 05:00"] = 2.0  # spans midnight: two wet days, one event
    rain.loc["2024-05-09 12:00"] = 0.5  # 0.5 mm: not an event
    daily_point = rain.resample("D").sum() * 1.2
    events = screen_rain_events(rain, daily_point)
    assert [e.event_id for e in events] == ["BJGRID_20240503_RAIN", "BJGRID_20240507_RAIN"]
    assert events[0].onset == pd.Timestamp("2024-05-03 08:00", tz=TZ)
    assert events[0].shock_end == pd.Timestamp("2024-05-03 20:00", tz=TZ)
    assert events[1].shock_end == pd.Timestamp("2024-05-08 06:00", tz=TZ)


def test_eligibility_flags_record_holiday_exclusion_and_reference_weeks():
    from urban_resilience.grid.events import eligibility_flags

    hours = pd.date_range("2024-03-01", periods=24 * 7 * 12, freq="h", tz=TZ)
    valid = pd.Series(True, index=hours)
    spec = EventSpec("E", pd.Timestamp("2024-04-13 09:00", tz=TZ), pd.Timestamp("2024-04-13 18:00", tz=TZ))
    flags = eligibility_flags(spec, valid, [], [])
    assert flags["eligible"] and flags["clean_reference_weeks"] >= 6
    holiday = eligibility_flags(spec, valid, [pd.Timestamp("2024-04-15")], [])
    assert holiday["holiday_overlap_or_adjacent"] and not holiday["eligible"]
    excluded = eligibility_flags(
        spec, valid, [], [{"start": "2024-04-01T00:00:00+08:00", "end": "2024-04-20T00:00:00+08:00"}]
    )
    assert excluded["registry_excluded_overlap"] and not excluded["eligible"]
    sparse = valid.copy()
    sparse[(sparse.index < pd.Timestamp("2024-04-10", tz=TZ)) | (sparse.index > pd.Timestamp("2024-04-25", tz=TZ))] = (
        False
    )
    thin = eligibility_flags(spec, sparse, [], [])
    assert thin["clean_reference_weeks"] < 3 and not thin["eligible"]


def test_gridded_precip_loader_city_series_and_nearest_point(tmp_path):
    from urban_resilience.data.gridded_precip import GriddedPrecip

    times = pd.date_range("2024-05-25", periods=48, freq="h").strftime("%Y-%m-%dT%H:%M").to_numpy().astype(str)
    lon = np.array([116.0, 116.1, 116.0, 116.1])
    lat = np.array([40.0, 40.0, 40.1, 40.1])
    precip = np.zeros((48, 4), dtype=np.float32)
    precip[10:14, 3] = 5.0
    path = tmp_path / "p.npz"
    np.savez_compressed(path, times=times, lon=lon, lat=lat, precip_mm=precip, source=np.asarray("test"))
    g = GriddedPrecip(path)
    assert g.times.tz is not None and len(g.times) == 48
    assert g.city_hourly().iloc[10] == pytest.approx(1.25)
    daily = g.city_daily()
    assert daily["max_point_mm"].iloc[0] == pytest.approx(20.0)
    assert g.nearest_index(np.array([116.09, 116.01]), np.array([40.09, 40.01])).tolist() == [3, 0]


def test_noise_band_tolerance_and_excess_targets():
    panel = _panel(noise=0.03, seed=2)
    event = compute_response(panel, _spec())
    summary = placebo_test(panel, _spec(), event, exclude_dates=[], max_weeks=4)
    per_unit = summary["per_unit"]
    assert {"deficit_noise_sd", "rel_deficit_noise_sd", "excess_drop", "excess_cumulative_loss"} <= set(per_unit)
    assert per_unit.loc["c2", "deficit_noise_sd"] > 0
    # excess = event value minus the unit's placebo mean: ~0 for unaffected units, ~effect size for affected ones
    assert abs(per_unit.loc["c2", "excess_drop"]) < 0.1 and per_unit.loc["c0", "excess_drop"] > 0.35
    loose = compute_response(panel, _spec(), recovery_tolerance=0.3)
    tight = compute_response(panel, _spec(), recovery_tolerance=np.full(6, 0.01))
    assert loose.metrics.loc["c0", "recovery_hours"] < tight.metrics.loc["c0", "recovery_hours"]


def test_weighted_median_and_daytype_pattern():
    from urban_resilience.grid.response import daytype_pattern, weighted_nanmedian

    values = np.array([[0.1, 0.2, 0.9, np.nan], [np.nan, np.nan, np.nan, np.nan]])
    weights = np.array([[1.0, 1.0, 10.0, 5.0], [1.0, 1.0, 1.0, 1.0]])
    out = weighted_nanmedian(values, weights)
    assert out[0] == 0.9 and np.isnan(out[1])  # the heavy unit dominates; unweighted median would be 0.2
    fri = pd.Timestamp("2024-05-24 23:00", tz=TZ)
    assert daytype_pattern(fri, fri + pd.Timedelta(hours=18)) == ("weekday", "weekend")
    sat = pd.Timestamp("2024-05-25 09:00", tz=TZ)
    assert daytype_pattern(sat, sat + pd.Timedelta(hours=8)) == ("weekend",)
    assert daytype_pattern(sat, pd.Timestamp("2024-05-26 00:00", tz=TZ)) == ("weekend",)  # exclusive end


def test_dominant_daytype_and_wider_placebo_pool():
    from urban_resilience.grid.response import dominant_daytype

    fri_night = pd.Timestamp("2024-05-24 23:00", tz=TZ)
    assert dominant_daytype(fri_night, fri_night + pd.Timedelta(hours=18)) == "weekend"  # 17 of 18 h on Saturday
    panel = _panel()
    strict = placebo_specs(panel, _spec(), [], max_weeks=10, mode="same_daytype")
    dominant = placebo_specs(panel, _spec(), [], max_weeks=10)
    assert len(dominant) >= len(strict)


def test_peak_spec_and_shrunk_standardisation():
    from urban_resilience.grid.targets import peak_spec, shrunk_standardised_excess

    onset = pd.Timestamp("2024-03-23 06:00", tz=TZ)
    spec = EventSpec("E", onset, onset + pd.Timedelta(hours=12), horizon_hours=48)
    hours = pd.date_range(onset, periods=12, freq="h")
    rain = pd.Series([0.5, 0.5, 1, 4, 8, 9, 7, 2, 1, 0.5, 0.4, 0.3], index=hours)
    peak = peak_spec(spec, rain)
    assert peak.onset == onset + pd.Timedelta(hours=4) and peak.shock_end == onset + pd.Timedelta(hours=7)  # >= 4.5 mm
    assert peak.window(TZ)[-1] == spec.window(TZ)[-1]  # same analysis end
    rng = np.random.default_rng(0)
    stack = rng.normal(0, 1, (4, 200)) * np.r_[np.full(100, 1.0), np.full(100, 3.0)]  # two noise levels
    volume = np.r_[np.full(100, 10.0), np.full(100, 1000.0)]
    z = shrunk_standardised_excess(np.full(200, 3.0), stack, volume, k=5.0)
    assert np.nanmedian(z[:100]) > 2 * np.nanmedian(z[100:])  # same excess counts for more in quieter units
    assert np.isfinite(z).all()


def test_four_r_net_beyond_city_metrics():
    from urban_resilience.grid.response import four_r_metrics

    spec = EventSpec("E", pd.Timestamp("2024-03-23 09:00", tz=TZ), pd.Timestamp("2024-03-23 15:00", tz=TZ))
    hours = spec.pre_hours + spec.shock_hours + spec.horizon_hours
    n = 1003  # 3 units of interest plus 1000 unchanged far units, so the citywide ratio stays ~1
    expected = np.full((hours, n), 100.0)
    observed = expected.copy()
    s0, s1 = spec.pre_hours, spec.pre_hours + spec.shock_hours
    observed[s0:s1, 0] = 50.0  # unit 0 loses 300 persons during the shock
    observed[s1 : s1 + 6, 0] = 125.0  # and makes up 150 afterwards (postponed, not cancelled)
    observed[s0:s1, 1] = 130.0  # neighbour 1 gains 180 during the shock (absorbs part of the loss)
    x = np.r_[0.0, 0.5, 50.0, 100.0 + np.arange(n - 3) * 5.0]
    cells = pd.DataFrame({"x_km": x, "y_km": 0.0}, index=[f"u{i}" for i in range(n)])
    m = four_r_metrics(observed, expected, spec, cells)
    assert m["rebound_ratio"][0] == pytest.approx(0.5, rel=0.02)
    assert m["neighbour_absorption"][0] == pytest.approx(0.6, rel=0.02)
    assert m["rebound_gain"][0] == pytest.approx(150 / 600, rel=0.02)  # per expected shock-period activity
    assert m["neighbour_gain"][0] == pytest.approx(180 / 600, rel=0.02)
    assert m["shock_loss"][0] == pytest.approx(300 / 1200 - 150 / 1200, rel=0.02)  # shock + 6 h tail, net
    assert np.isnan(m["rebound_ratio"][1]) and np.isnan(m["neighbour_absorption"][2])  # no loss -> undefined

    # a citywide drop is not a beyond-city loss: no ratios, no relative shock loss
    city = expected.copy()
    city[s0:s1] = 80.0
    m = four_r_metrics(city, expected, spec, cells)
    assert np.isnan(m["rebound_ratio"]).all() and np.allclose(m["rel_shock_loss"], 0.0)
    assert m["shock_loss"][0] == pytest.approx(120 / 1200)

    # noise does not accumulate: symmetric noise leaves the net gains near zero
    rng = np.random.default_rng(0)
    noisy = expected * (1 + 0.1 * rng.standard_normal(expected.shape))
    m = four_r_metrics(noisy, expected, spec, cells)
    assert abs(np.nanmedian(m["rebound_gain"])) < 0.05 and abs(np.nanmedian(m["neighbour_gain"])) < 0.05


def test_city_shock_loss_and_its_placebo_z():
    from urban_resilience.grid.response import city_shock_loss, city_z

    panel = _panel(noise=0.02)
    spec = _spec()
    # two of five supported units lose 50%: a local loss, not a citywide one (the typical unit is unaffected)
    event = compute_response(panel, spec, min_expected=5.0)
    assert abs(city_shock_loss(event)) < 0.02
    placebo = placebo_test(panel, spec, event, exclude_dates=[])
    assert len(placebo["city_shock_loss_placebo"]) == len(placebo["placebo_onsets"])
    # every unit loses 30%: a citywide loss
    everyone = compute_response(_panel(noise=0.02, affected=(0, 1, 2, 3, 4)), spec, min_expected=5.0)
    assert city_shock_loss(everyone) > 0.2
    assert city_z(city_shock_loss(everyone), placebo["city_shock_loss_placebo"]) > 5
    assert np.isnan(city_z(0.2, [0.0, 0.1])) and city_z(0.3, [0.0, 0.1, 0.2]) == pytest.approx(2.0)
