"""Per-unit event responses: curves and resilience metrics (the prediction targets).

For each spatial unit ``i`` and event, with label baseline ``B_i(t)`` and observed activity ``A_i(t)``:

* ``deficit``          D_i(t) = (B_i - A_i) / B_i  -- share of expected activity lost (negative = above normal);
* ``relative_deficit`` D_i(t) - median_j D_j(t)    -- the unit's loss beyond the citywide common movement.

Both use centred 3-hour sums, D = (sum B - sum A) / sum B (labels only; features never see this window).

Metrics (computed for both curves):

* ``drop``            peak smoothed deficit during the shock period (primary target, "how much is lost");
* ``cumulative_loss`` sum of positive deficit from onset to the end of the recovery horizon, in
                      baseline-hour units (primary target, resilience-triangle area);
* ``recovery_hours``  hours from onset until the deficit stays at or below the unit's recovery tolerance for
                      ``recovery_run`` consecutive hours after the trough; censored at the horizon;
* ``recovery_level``  median A/B over the last 24 hours of the horizon ("recovered to what share");
* ``tau``             exponential recovery constant fitted to the post-trough deficit (secondary; NaN when the
                      decay is not identifiable).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional

import warnings

import numpy as np
import pandas as pd

from urban_resilience.grid.baseline import HourOfWeekBaseline, counterfactual_baseline
from urban_resilience.grid.panel import GridPanel

SMOOTH_HOURS = 3


@dataclass(frozen=True)
class EventSpec:
    """An event (or placebo) window: onset, end of the shock, hours before and recovery horizon after."""

    event_id: str
    onset: pd.Timestamp
    shock_end: pd.Timestamp
    hazard_type: str = "rainstorm"
    pre_hours: int = 24
    horizon_hours: int = 48  # after shock_end
    notes: Dict[str, Any] = field(default_factory=dict, compare=False, hash=False)

    @property
    def shock_hours(self) -> int:
        return int((self.shock_end - self.onset) / pd.Timedelta(hours=1))

    def window(self, tz) -> pd.DatetimeIndex:
        start = _local(self.onset, tz) - pd.Timedelta(hours=self.pre_hours)
        hours = self.pre_hours + self.shock_hours + self.horizon_hours
        return pd.date_range(start, periods=hours, freq="h")

    def shifted(self, delta: pd.Timedelta, suffix: str) -> "EventSpec":
        return EventSpec(
            f"{self.event_id}{suffix}",
            self.onset + delta,
            self.shock_end + delta,
            self.hazard_type,
            self.pre_hours,
            self.horizon_hours,
            {"placebo_of": self.event_id},
        )


@dataclass
class ResponseResult:
    """Observed and expected series, deficit curves and per-unit metrics for one event window."""

    spec: EventSpec
    unit_ids: List[str]
    hours_from_onset: np.ndarray  # (H,)
    observed: np.ndarray  # (H, N)
    expected: np.ndarray  # (H, N)
    deficit: np.ndarray  # (H, N) smoothed
    relative_deficit: np.ndarray  # (H, N) smoothed
    city_deficit: np.ndarray  # (H,) cross-unit median of the smoothed deficit
    metrics: pd.DataFrame  # one row per unit


def _local(value, tz) -> pd.Timestamp:
    value = pd.Timestamp(value)
    return value.tz_localize(tz) if value.tzinfo is None else value.tz_convert(tz)


def _rolling_sum(x: np.ndarray, hours: int = SMOOTH_HOURS) -> np.ndarray:
    """Centred ``hours``-hour sums; NaN if any hour in the window is missing (strict, no partial windows)."""
    return pd.DataFrame(x).rolling(hours, center=True, min_periods=hours).sum().to_numpy()


def _fit_tau(curve: np.ndarray, trough: int, min_points: int = 4, min_depth: float = 0.1) -> tuple[float, float]:
    """Log-linear fit D(t) = D0 exp(-(t - trough)/tau) on post-trough positive deficit; (tau, r2) or NaNs."""
    segment = curve[trough:]
    if len(segment) < min_points or not np.isfinite(segment[0]) or segment[0] < min_depth:
        return np.nan, np.nan
    hours = np.arange(len(segment), dtype=float)
    keep = np.isfinite(segment) & (segment > 0.02)
    # stop at the first non-positive point: later rebounds are not part of the decay
    if not keep.all():
        first_bad = int(np.argmin(keep))
        keep[first_bad:] = False
    if keep.sum() < min_points:
        return np.nan, np.nan
    y = np.log(segment[keep])
    slope, intercept = np.polyfit(hours[keep], y, 1)
    if slope >= 0:
        return np.nan, np.nan
    fitted = intercept + slope * hours[keep]
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan
    return float(-1.0 / slope), r2


def _metrics(
    curve: np.ndarray,
    ratio: np.ndarray,
    spec: EventSpec,
    prefix: str,
    recovery_tolerance: Any,
    recovery_run: int,
) -> Dict[str, np.ndarray]:
    onset = spec.pre_hours
    shock_end = onset + spec.shock_hours
    horizon_end = shock_end + spec.horizon_hours
    n = curve.shape[1]
    shock = curve[onset:shock_end]
    all_nan = ~np.isfinite(shock).any(axis=0)
    drop = np.where(all_nan, np.nan, np.nanmax(np.where(np.isfinite(shock), shock, -np.inf), axis=0))
    trough = onset + np.where(all_nan, 0, np.nanargmax(np.where(np.isfinite(shock), shock, -np.inf), axis=0))
    after = curve[onset:horizon_end]
    cumulative = np.nansum(np.clip(after, 0, None), axis=0)
    cumulative[~np.isfinite(after).any(axis=0)] = np.nan

    tolerance = np.broadcast_to(np.asarray(recovery_tolerance, dtype=float), (n,))
    recovery = np.full(n, np.nan)
    censored = np.zeros(n, dtype=bool)
    tau = np.full(n, np.nan)
    tau_r2 = np.full(n, np.nan)
    for i in range(n):
        if all_nan[i]:
            continue
        ok = curve[trough[i] : horizon_end, i] <= tolerance[i]
        run = 0
        hit = None
        for k, flag in enumerate(ok):
            run = run + 1 if flag else 0
            if run >= recovery_run:
                hit = k - recovery_run + 1
                break
        if hit is None:
            recovery[i] = horizon_end - onset
            censored[i] = True
        else:
            recovery[i] = trough[i] + hit - onset
        tau[i], tau_r2[i] = _fit_tau(curve[:horizon_end, i], trough[i])
    tail = ratio[max(onset, horizon_end - 24) : horizon_end]
    with np.errstate(all="ignore"):
        level = np.nanmedian(tail, axis=0)
    return {
        f"{prefix}drop": drop,
        f"{prefix}trough_hour": np.where(all_nan, np.nan, trough - onset),
        f"{prefix}cumulative_loss": cumulative,
        f"{prefix}recovery_hours": recovery,
        f"{prefix}recovery_censored": censored,
        f"{prefix}recovery_level": level,
        f"{prefix}tau": tau,
        f"{prefix}tau_r2": tau_r2,
    }


def compute_response(
    panel: GridPanel,
    spec: EventSpec,
    baseline: Optional[HourOfWeekBaseline] = None,
    exclude_dates: Optional[Iterable[pd.Timestamp]] = None,
    min_expected: float = 5.0,
    recovery_tolerance: Any = 0.05,
    rel_recovery_tolerance: Any = None,
    recovery_run: int = 3,
    weeks_before: int = 6,
    weeks_after: int = 6,
) -> ResponseResult:
    """Curves and metrics for every unit of ``panel`` for one event (or placebo) specification."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # unsupported units are all-NaN by design
        return _compute_response(
            panel,
            spec,
            baseline,
            exclude_dates,
            min_expected,
            recovery_tolerance,
            rel_recovery_tolerance,
            recovery_run,
            weeks_before,
            weeks_after,
        )


def _compute_response(
    panel,
    spec,
    baseline,
    exclude_dates,
    min_expected,
    recovery_tolerance,
    rel_recovery_tolerance,
    recovery_run,
    weeks_before,
    weeks_after,
) -> ResponseResult:
    tz = panel.timestamps.tz
    window = spec.window(tz)
    if baseline is None:
        baseline = counterfactual_baseline(
            panel,
            spec.onset,
            spec.shock_end + pd.Timedelta(hours=spec.horizon_hours),
            weeks_before,
            weeks_after,
            exclude_dates=exclude_dates,
        )
    rows = panel.timestamps.get_indexer(window)
    if (rows < 0).any():
        raise ValueError(f"{spec.event_id}: window {window[0]}..{window[-1]} is outside the panel")
    observed = np.asarray(panel.values[rows], dtype=np.float64)
    observed[~panel.valid_hour[rows]] = np.nan
    expected = baseline.expected(window)
    return _series_response(
        panel, spec, observed, expected, min_expected, recovery_tolerance, rel_recovery_tolerance, recovery_run
    )


def series_response(
    panel: GridPanel,
    spec: EventSpec,
    observed: np.ndarray,
    expected: np.ndarray,
    min_expected: float = 5.0,
    recovery_tolerance: Any = 0.05,
    rel_recovery_tolerance: Any = None,
    recovery_run: int = 3,
) -> ResponseResult:
    """Curves and metrics from given observed and expected series (H, N) over ``spec``'s window.

    The second half of ``compute_response``; used directly by the semi-synthetic test, which injects known
    mechanisms into the observed series of an ordinary day (``urban_resilience.grid.injection``).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return _series_response(
            panel,
            spec,
            np.asarray(observed, dtype=np.float64),
            expected,
            min_expected,
            recovery_tolerance,
            rel_recovery_tolerance,
            recovery_run,
        )


def _series_response(
    panel,
    spec,
    observed,
    expected,
    min_expected,
    recovery_tolerance,
    rel_recovery_tolerance,
    recovery_run,
) -> ResponseResult:
    window = spec.window(panel.timestamps.tz)
    # Ratio of centred 3-hour sums: steadier than smoothing hourly ratios and keeps low-volume units supported at
    # night. ``min_expected`` applies to the 3-hour expected sum.
    obs_sum = _rolling_sum(observed)
    exp_sum = _rolling_sum(expected)
    supported = exp_sum >= min_expected
    with np.errstate(all="ignore"):
        deficit = np.where(supported, (exp_sum - obs_sum) / exp_sum, np.nan)
        ratio = np.where(supported, obs_sum / exp_sum, np.nan)
    # Citywide reference: median weighted by expected volume, so many low-volume units cannot dominate it.
    city = weighted_nanmedian(deficit, np.where(supported, exp_sum, 0.0))
    relative = deficit - city[:, None]

    columns: Dict[str, Any] = {
        "expected_mean": np.nanmean(expected, axis=0),
        "supported_share": supported.mean(axis=0),
        "observed_valid_share": np.isfinite(observed).mean(axis=0),
    }
    columns.update(_metrics(deficit, ratio, spec, "", recovery_tolerance, recovery_run))
    rel_tolerance = recovery_tolerance if rel_recovery_tolerance is None else rel_recovery_tolerance
    columns.update(_metrics(relative, ratio, spec, "rel_", rel_tolerance, recovery_run))
    columns.update(four_r_metrics(observed, expected, spec, panel.cells))
    metrics = pd.DataFrame(columns, index=pd.Index(panel.unit_ids, name="unit_id"))
    metrics["identifiable"] = (metrics["supported_share"] >= 0.9) & (metrics["observed_valid_share"] >= 0.9)
    hours_from_onset = np.arange(len(window)) - spec.pre_hours
    return ResponseResult(spec, panel.unit_ids, hours_from_onset, observed, expected, deficit, relative, city, metrics)


def _share_above(z: np.ndarray, threshold: float) -> float:
    """Share of units with a finite score above ``threshold`` (unsupported units are not counted)."""
    finite = np.isfinite(z)
    return float(np.mean(z[finite] > threshold)) if finite.any() else float("nan")


PRIMARY = (
    "drop",
    "cumulative_loss",
    "rel_drop",
    "rel_cumulative_loss",
    "shock_loss",
    "rel_shock_loss",
    "rebound_ratio",
    "rebound_gain",
    "neighbour_absorption",
    "neighbour_gain",
)
SHOCK_TAIL_HOURS = 6


def four_r_metrics(
    observed: np.ndarray,
    expected: np.ndarray,
    spec: EventSpec,
    cells: pd.DataFrame,
    adapt_hours: int = 24,
    neighbours: int = 8,
    radius_km: float = 2.0,
    min_loss_share: float = 0.05,
    tail_hours: int = SHOCK_TAIL_HOURS,
) -> Dict[str, np.ndarray]:
    """Shock-period loss, adaptation and redundancy per unit, from net gaps beyond the citywide movement.

    The beyond-city gap is ``g_i(t) = A_i(t) - r(t) B_i(t)``, where ``r(t)`` is the citywide hourly ratio: the median
    of ``A_i(t) / B_i(t)`` weighted by ``B_i(t)``. The median keeps a minority of units with large local losses from
    pulling the reference down (an aggregate ratio would make their untouched neighbours look as if they gained).
    Gaps are summed *net* (no hourly clipping), so ordinary-day noise cancels instead of accumulating.

    * ``shock_loss``  (robustness, short shocks): share of expected activity lost from onset to ``tail_hours`` after
      the shock; ``rel_shock_loss`` the same beyond the citywide movement (``-sum g / sum B``).
    * ``rebound_gain`` (adaptation): net beyond-city gain in the ``adapt_hours`` after the shock, per expected
      shock-period activity; ``rebound_ratio`` the same gain as a share of the net beyond-city shock loss.
    * ``neighbour_gain`` (redundancy): net beyond-city gain of the k nearest units (within ``radius_km``) during the
      shock, per the unit's expected shock-period activity; ``neighbour_absorption`` as a share of the unit's net
      beyond-city shock loss (clipped to [-5, 5]).

    The two ratios are NaN where the unit's net beyond-city loss is below ``min_loss_share`` of its expected
    shock-period activity. Test the gains (their placebo z), use the ratios as effect sizes: on ordinary days the
    denominator is noise, so the ratios are heavy-tailed (see ``urban_resilience.grid.injection``).
    """
    from scipy.spatial import cKDTree

    onset = spec.pre_hours
    end = onset + spec.shock_hours
    hours = observed.shape[0]
    ok = np.isfinite(observed) & np.isfinite(expected)
    obs = np.where(ok, observed, 0.0)
    exp = np.where(ok, expected, 0.0)
    with np.errstate(all="ignore"):
        ratio = np.where(exp > 0, obs / np.where(exp > 0, exp, 1.0), np.nan)
    city = weighted_nanmedian(ratio, exp)
    gap = obs - np.nan_to_num(city, nan=1.0)[:, None] * exp
    shock, tail = slice(onset, end), slice(onset, min(end + tail_hours, hours))
    shock_exp = exp[shock].sum(axis=0)
    tail_exp = exp[tail].sum(axis=0)
    net_loss = -gap[shock].sum(axis=0)
    post_gain = gap[end : end + adapt_hours].sum(axis=0)
    neighbour = np.full(len(net_loss), np.nan)
    if {"x_km", "y_km"} <= set(cells.columns) and len(cells) > 1:
        xy = cells[["x_km", "y_km"]].to_numpy()
        k = min(neighbours + 1, len(xy))
        dist, idx = cKDTree(xy).query(xy, k=k, distance_upper_bound=radius_km)
        shock_gap = gap[shock].sum(axis=0)
        neighbour = np.zeros(len(xy))
        for col in range(1, k):
            valid = np.isfinite(dist[:, col])
            neighbour[valid] += shock_gap[idx[valid, col]]
    supported = shock_exp > 0
    lost = supported & (net_loss >= min_loss_share * shock_exp)
    with np.errstate(all="ignore"):
        per_expected = np.where(supported, 1.0 / np.where(supported, shock_exp, 1.0), np.nan)
        out = {
            "shock_loss": np.where(tail_exp > 0, (exp[tail].sum(axis=0) - obs[tail].sum(axis=0)) / tail_exp, np.nan),
            "rel_shock_loss": np.where(tail_exp > 0, -gap[tail].sum(axis=0) / tail_exp, np.nan),
            "rebound_gain": post_gain * per_expected,
            "rebound_ratio": np.where(lost, post_gain / np.where(lost, net_loss, 1.0), np.nan),
            "neighbour_gain": neighbour * per_expected,
            "neighbour_absorption": np.where(lost, np.clip(neighbour / np.where(lost, net_loss, 1.0), -5, 5), np.nan),
            "shock_gap_persons": (obs[shock] - exp[shock]).sum(axis=0),
        }
    return out


def city_shock_loss(result: ResponseResult, tail_hours: int = SHOCK_TAIL_HOURS) -> float:
    """Share of expected activity the *typical* unit lost from onset to ``tail_hours`` after the shock.

    The citywide movement is the hourly median of A/B weighted by B (identifiable units), the reference of the
    beyond-city gaps in ``four_r_metrics``; widespread local losses therefore do not count as a citywide loss. Ordinary
    days differ by citywide swings that every unit shares, so a citywide drop is tested once, at city level, against
    the same quantity on the placebo days -- not unit by unit, where the shared swing drowns it.
    """
    spec = result.spec
    onset = spec.pre_hours
    end = min(onset + spec.shock_hours + tail_hours, result.observed.shape[0])
    keep = result.metrics["identifiable"].to_numpy(bool)
    obs, exp = result.observed[onset:end][:, keep], result.expected[onset:end][:, keep]
    ok = np.isfinite(obs) & np.isfinite(exp) & (exp > 0)
    with np.errstate(all="ignore"):
        ratio = np.where(ok, obs / np.where(ok, exp, 1.0), np.nan)
    city = weighted_nanmedian(ratio, np.where(ok, exp, 0.0))
    weight = np.where(ok, exp, 0.0).sum(axis=1)
    use = np.isfinite(city) & (weight > 0)
    if not use.any():
        return float("nan")
    return float(np.sum((1.0 - city[use]) * weight[use]) / weight[use].sum())


def city_z(value: float, null: Iterable[float]) -> float:
    """z value of a city-level quantity against its placebo-day values (NaN with fewer than 3)."""
    null = np.asarray([v for v in null if np.isfinite(v)], dtype=float)
    if len(null) < 3 or not np.isfinite(value):
        return float("nan")
    sd = null.std(ddof=1)
    return float((value - null.mean()) / sd) if sd > 0 else float("nan")


def _day_type(ts: pd.Timestamp) -> str:
    return "weekend" if ts.dayofweek >= 5 else "weekday"


def daytype_pattern(start: pd.Timestamp, end: pd.Timestamp) -> tuple:
    """Day types of every calendar day the shock period touches, e.g. ("weekday", "weekend") for Fri night-Sat."""
    last = end - pd.Timedelta(seconds=1)
    days = pd.date_range(start.normalize(), last.normalize(), freq="D")
    return tuple(_day_type(day) for day in days)


def dominant_daytype(start: pd.Timestamp, end: pd.Timestamp) -> str:
    """Day type of the calendar day holding most of the hours in [start, end) (earliest day on ties)."""
    hours = pd.date_range(start, end, freq="h", inclusive="left")
    if not len(hours):
        return _day_type(start)
    counts = pd.Series(1, index=hours).groupby(hours.normalize()).sum()
    return _day_type(counts.idxmax())


def weighted_nanmedian(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Row-wise weighted median ignoring NaN values and zero weights; NaN where a row has no usable value."""
    out = np.full(values.shape[0], np.nan)
    for t in range(values.shape[0]):
        ok = np.isfinite(values[t]) & (weights[t] > 0)
        if not ok.any():
            continue
        v, w = values[t, ok], weights[t, ok]
        order = np.argsort(v)
        cum = np.cumsum(w[order])
        out[t] = v[order][np.searchsorted(cum, 0.5 * cum[-1])]
    return out


def placebo_specs(
    panel: GridPanel,
    spec: EventSpec,
    exclude_dates: Iterable[pd.Timestamp],
    max_weeks: int = 16,
    mode: str = "dominant_daytype",
) -> List[EventSpec]:
    """Placebo windows at the event's clock time whose full window is valid and free of excluded dates.

    ``mode="dominant_daytype"`` (default) shifts by whole days and keeps placebos whose dominant day -- the calendar
    day holding most of the shock hours -- has the event's day type; ``mode="same_daytype"`` shifts by whole days and keeps placebos whose shock period covers the same sequence of
    day types as the event's (e.g. Friday night into Saturday -> weekday, weekend); ``mode="same_weekday"`` shifts by whole weeks. Each placebo keeps its own hour-of-week
    baseline, so weekday differences are absorbed; the larger same-day-type pool stabilises per-unit nulls.
    """
    excluded = {pd.Timestamp(d).date() for d in exclude_dates}
    tz = panel.timestamps.tz
    pattern = daytype_pattern(spec.onset, spec.shock_end)
    dominant = dominant_daytype(spec.onset, spec.shock_end)
    event_days = set(spec.window(tz).date)
    if mode == "same_weekday":
        shifts = [pd.Timedelta(weeks=k) for k in range(-max_weeks, max_weeks + 1) if k]
    elif mode in ("same_daytype", "dominant_daytype"):
        shifts = [pd.Timedelta(days=k) for k in range(-7 * max_weeks, 7 * max_weeks + 1) if k]
    else:
        raise ValueError(f"Unknown placebo mode {mode!r}")
    out = []
    for delta in shifts:
        candidate = spec.shifted(delta, f"__placebo_{delta.days:+d}d")
        if mode == "same_daytype" and daytype_pattern(spec.onset + delta, spec.shock_end + delta) != pattern:
            continue
        if mode == "dominant_daytype" and dominant_daytype(spec.onset + delta, spec.shock_end + delta) != dominant:
            continue
        window = candidate.window(tz)
        days = set(window.date)
        if days & event_days:
            continue
        rows = panel.timestamps.get_indexer(window)
        if (rows < 0).any() or not panel.valid_hour[rows].all():
            continue
        if days & excluded:
            continue
        out.append(candidate)
    return out


def placebo_test(
    panel: GridPanel,
    spec: EventSpec,
    event: ResponseResult,
    exclude_dates: Iterable[pd.Timestamp],
    max_weeks: int = 16,
    mode: str = "dominant_daytype",
    **kwargs: Any,
) -> Dict[str, Any]:
    """Per-unit null distributions of the primary metrics from placebo dates and the event's standing in them.

    Each placebo uses its own counterfactual baseline (built without the placebo days); the real event's
    dates are added to the exclusions so it never leaks into a placebo baseline.
    """
    exclude = set(pd.Timestamp(d).date() for d in exclude_dates)
    exclude.update(spec.window(panel.timestamps.tz).date)
    candidates = placebo_specs(panel, spec, exclude, max_weeks, mode)
    null: Dict[str, List[np.ndarray]] = {m: [] for m in PRIMARY}
    specs, unsupported = [], []
    noise_abs: List[np.ndarray] = []
    noise_rel: List[np.ndarray] = []
    city_null: List[float] = []
    for placebo in candidates:
        result = compute_response(panel, placebo, exclude_dates=exclude, **kwargs)
        if np.isfinite(result.metrics["drop"].to_numpy()).mean() < 0.5:
            unsupported.append(placebo.onset.isoformat())  # its own label baseline lacks clean weeks
            continue
        specs.append(placebo)
        city_null.append(city_shock_loss(result))
        for m in PRIMARY:
            null[m].append(result.metrics[m].to_numpy())
        after = slice(placebo.pre_hours, None)
        noise_abs.append(result.deficit[after])
        noise_rel.append(result.relative_deficit[after])
    summary: Dict[str, Any] = {
        "placebo_mode": mode,
        "placebo_onsets": [s.onset.isoformat() for s in specs],
        "placebo_dropped_unsupported_baseline": unsupported,
    }
    summary["city_shock_loss"] = city_shock_loss(event)
    summary["city_shock_loss_placebo"] = city_null
    summary["city_shock_loss_z"] = city_z(summary["city_shock_loss"], city_null)
    if len(specs) < 3:
        summary["status"] = "insufficient_placebos"
        return summary
    columns = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # unsupported units are all-NaN by design
        for m in PRIMARY:
            stack = np.vstack(null[m])  # (P, N)
            value = event.metrics[m].to_numpy()
            mean, sd = np.nanmean(stack, axis=0), np.nanstd(stack, axis=0, ddof=1)
            with np.errstate(all="ignore"):
                columns[f"{m}_z"] = (value - mean) / np.where(sd > 0, sd, np.nan)
            exceed = np.sum(stack >= value[None, :], axis=0)
            columns[f"{m}_p"] = (1 + exceed) / (1 + np.isfinite(stack).sum(axis=0))
            columns[f"{m}_null_mean"] = mean
        summary["status"] = "ok"
        # Per-unit noise of the smoothed deficit on ordinary days, pooled over placebo hours after onset.
        columns["deficit_noise_sd"] = np.nanstd(np.vstack(noise_abs), axis=0)
        columns["rel_deficit_noise_sd"] = np.nanstd(np.vstack(noise_rel), axis=0)
        for m in PRIMARY:
            columns[f"excess_{m}"] = event.metrics[m].to_numpy() - columns[f"{m}_null_mean"]
        summary["per_unit"] = pd.DataFrame(columns, index=event.metrics.index)
        summary["null_stack"] = {m: np.vstack(null[m]).astype(np.float32) for m in PRIMARY}  # (P, N), not JSON
        # Citywide check: share of units with z > 2 at the event vs the same share on each placebo, where each
        # placebo is scored against the remaining placebos (leave-one-out). Works with few placebos, unlike p <= 0.05
        # whose floor is 1 / (1 + n_placebos).
        for m in PRIMARY:
            stack = np.vstack(null[m])
            loo_shares = []
            for k in range(len(specs)):
                rest = np.delete(stack, k, axis=0)
                sd = np.nanstd(rest, axis=0, ddof=1)
                with np.errstate(all="ignore"):
                    z_k = (stack[k] - np.nanmean(rest, axis=0)) / np.where(sd > 0, sd, np.nan)
                loo_shares.append(_share_above(z_k, 2.0))
            summary[f"{m}_share_z2_event"] = _share_above(columns[f"{m}_z"], 2.0)
            summary[f"{m}_share_z2_placebo"] = loo_shares
    return summary
