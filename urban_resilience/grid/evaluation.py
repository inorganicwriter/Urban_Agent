"""Hypothesis A evaluation harness (as fixed in docs/preregistration_grid_v1.md, section 6).

* H-A1 (primary): within each event, 5-fold spatial block CV (4 km blocks); compare model A (E + B features) with
  model A+M (E + B + M + H) by the Spearman correlation of out-of-fold predictions with observed targets.
* H-A2: train on training events, predict held-out events. In ``calibration`` mode (development only) this is
  leave-one-event-group-out over the calibration events; in ``test`` mode, train on all calibration events and
  predict the test events.
* Uncertainty: 1,000 spatial-block bootstrap replicates per event, events averaged with equal weight.
* Decision for each test: supported if the 95% interval of the mean delta-rho is above 0, not supported if its
  upper bound is below 0.02, inconclusive otherwise; one-sided p = share of replicates with delta-rho <= 0, Holm
  across the eight (hypothesis, model, target) tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata
from sklearn.impute import SimpleImputer
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from urban_resilience.config import ProjectPaths

GRID = ProjectPaths.OUTPUTS_DIR / "grid"
TARGETS = ("excess_cumulative_loss", "excess_drop")  # pre-registered (section 6)
CANDIDATE_TARGETS = (
    "excess_cumulative_loss",
    "excess_drop",
    "std_excess_cumulative_loss",
    "std_excess_drop",
    "peak_std_excess_cumulative_loss",
    "peak_std_excess_drop",
    "excess_rebound_ratio",
    "excess_neighbour_absorption",
)
PRIMARY = ("H-A1", "lightgbm", "excess_cumulative_loss")
BLOCK_KM = 4.0
N_FOLDS = 5
N_BOOT = 1000
SEED = 42
LGBM_PARAMS = dict(
    num_leaves=31,
    learning_rate=0.05,
    n_estimators=300,
    min_child_samples=50,
    colsample_bytree=0.8,
    subsample=0.8,
    subsample_freq=1,
    random_state=SEED,
    verbose=-1,
)
RIDGE_ALPHAS = (0.1, 1.0, 10.0, 100.0)
EXCLUDED_COLUMNS = {"m_valid_days", "h_rain_days", "h_holiday_days"}
EVENT_LEVEL = ("e_shock_hours", "e_weekend", "e_onset_hour")  # constant within an event: cross-event only


def feature_groups(columns: Sequence[str], cross_event: bool) -> Dict[str, List[str]]:
    """Feature sets of the two compared models: A (event + built environment) and A+M (plus mobility and history)."""
    usable = [c for c in columns if c not in EXCLUDED_COLUMNS]
    e = [c for c in usable if c.startswith("e_") and (cross_event or c not in EVENT_LEVEL)]
    b = [c for c in usable if c.startswith("b_")]
    m = [c for c in usable if c.startswith("m_")]
    h = [c for c in usable if c.startswith("h_")]
    return {"A": e + b, "A+M": e + b + m + h}


@dataclass
class EventData:
    """Features and targets of one event's analysis units, with the usable feature columns."""

    event_id: str
    frame: pd.DataFrame  # features + targets + x_km/y_km, identifiable units only
    feature_columns: List[str] = field(default_factory=list)


MIN_PRE_EVENT_DAILY = 300.0  # analysis inclusion, judged on pre-event activity only


def load_event_data(
    event_id: str,
    panel: str = "1000m",
    primary_units_only: bool = True,
    min_pre_event_daily: Optional[float] = MIN_PRE_EVENT_DAILY,
    bundle=None,
) -> EventData:
    """Joins one event's pre-event features and targets, keeping the units the pre-registration includes. Unit
    coordinates come from the panel (``bundle``, default the local Beijing bundle)."""
    features = pd.read_csv(
        GRID / "features" / event_id / panel / "features.csv", index_col="unit_id", dtype={"unit_id": str}
    )
    targets = pd.read_csv(
        GRID / "targets" / event_id / panel / "units.csv", index_col="unit_id", dtype={"unit_id": str}
    )
    keep = targets["identifiable"].astype(bool)
    if primary_units_only and "unit_scale_m" in targets:
        keep &= targets["unit_scale_m"] == 500
    cells = None
    try:
        from urban_resilience.data import default_beijing_bundle

        loaded = (bundle or default_beijing_bundle(grid_root=GRID)).load_panel(panel).cells
        if len(targets.index.intersection(loaded.index)) > 0 and {"x_km", "y_km"} <= set(loaded.columns):
            cells = loaded
    except FileNotFoundError:  # no panel at hand: coordinates from the target table
        cells = None
    if cells is None:
        cells = targets[["longitude", "latitude"]].copy()
        lat0 = float(cells["latitude"].mean())
        cells["x_km"] = (cells["longitude"] - cells["longitude"].min()) * 111.320 * np.cos(np.radians(lat0))
        cells["y_km"] = (cells["latitude"] - cells["latitude"].min()) * 110.574
    if min_pre_event_daily is not None and "m_log_volume" in features:
        # The expanded panel's whole-period threshold reads post-event days; inclusion here uses only the
        # pre-event mean daily inflow (m_log_volume = log1p of it, computed before the cut-off).
        pre_event_daily = np.expm1(features["m_log_volume"]).reindex(targets.index)
        keep &= pre_event_daily >= min_pre_event_daily
    available = [t for t in CANDIDATE_TARGETS if t in targets]
    frame = features.join(targets.loc[keep, available], how="inner").join(cells[["x_km", "y_km"]])
    frame = frame.dropna(subset=[t for t in TARGETS if t in frame])
    unplaced = frame.index[~np.isfinite(frame[["x_km", "y_km"]].to_numpy(dtype=float)).all(axis=1)]
    if len(unplaced):  # NaN coordinates would all fall into one spatial block of the CV and the bootstrap
        raise ValueError(
            f"{event_id}/{panel}: {len(unplaced)} units have no coordinates in the panel's cell table "
            f"(e.g. {list(unplaced[:3])}): the panel and the targets do not describe the same units"
        )
    return EventData(event_id, frame, list(features.columns))


def subset_for_target(data: EventData, target: str) -> EventData:
    """Units with a finite value of ``target`` (4R targets are undefined where a unit did not lose)."""
    return EventData(
        data.event_id, data.frame[np.isfinite(data.frame[target].to_numpy(dtype=float))], data.feature_columns
    )


def spatial_blocks(frame: pd.DataFrame, block_km: float = BLOCK_KM) -> np.ndarray:
    """Square spatial block id of every unit (``block_km`` side), for cross-validation and the bootstrap."""
    bx = np.floor(frame["x_km"].to_numpy() / block_km).astype(int)
    by = np.floor(frame["y_km"].to_numpy() / block_km).astype(int)
    return bx * 100_000 + by


def block_folds(blocks: np.ndarray, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Assigns whole spatial blocks to cross-validation folds (seeded)."""
    unique = np.unique(blocks)
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of_block = dict(zip(unique[order], np.arange(len(unique)) % n_folds))
    return np.array([fold_of_block[b] for b in blocks])


def make_model(kind: str):
    """The fixed-parameter LightGBM or Ridge model of the pre-registration."""
    if kind == "lightgbm":
        import lightgbm as lgb

        return lgb.LGBMRegressor(**LGBM_PARAMS, n_jobs=4)
    if kind == "ridge":
        return make_pipeline(
            SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
            StandardScaler(),
            RidgeCV(alphas=RIDGE_ALPHAS, cv=5),
        )
    raise ValueError(kind)


def _fit_predict(kind: str, x_train: pd.DataFrame, y_train: np.ndarray, x_test: pd.DataFrame) -> np.ndarray:
    model = make_model(kind)
    model.fit(x_train, y_train)
    return np.asarray(model.predict(x_test), dtype=float)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman correlation over finite pairs; NaN with fewer than 10 pairs or a constant input."""
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return float("nan")
    return float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1])


def top_decile_hit_rate(pred: np.ndarray, obs: np.ndarray) -> float:
    """Share of the observed top 10% of units that are also in the predicted top 10%."""
    k = max(1, int(round(0.1 * len(obs))))
    return len(set(np.argsort(-pred)[:k]) & set(np.argsort(-obs)[:k])) / k


def morans_i(values: np.ndarray, xy: np.ndarray, k: int = 8) -> float:
    """Moran's I of ``values`` with row-standardised k-nearest-neighbour weights."""
    z = values - values.mean()
    _, idx = cKDTree(xy).query(xy, k=k + 1)
    neighbour_mean = z[idx[:, 1:]].mean(axis=1)
    return float(np.sum(z * neighbour_mean) / np.sum(z * z))  # row-standardised kNN weights


def within_event_predictions(data: EventData, target: str, kind: str) -> Dict[str, np.ndarray]:
    """Out-of-fold predictions of models A and A+M within one event (spatial block CV)."""
    frame = data.frame
    folds = block_folds(spatial_blocks(frame))
    groups = feature_groups(data.feature_columns, cross_event=False)
    y = frame[target].to_numpy()
    out = {}
    for name, cols in groups.items():
        pred = np.full(len(frame), np.nan)
        for f in range(N_FOLDS):
            train, test = folds != f, folds == f
            if test.any() and train.sum() > 50:
                pred[test] = _fit_predict(kind, frame.loc[train, cols], y[train], frame.loc[test, cols])
        out[name] = pred
    return out


def cross_event_predictions(
    train: Sequence[EventData], test: EventData, target: str, kind: str
) -> Dict[str, np.ndarray]:
    """Predictions for a test event from models A and A+M trained on other events (H-A2)."""
    columns = sorted(set.intersection(*[set(d.feature_columns) for d in list(train) + [test]]))
    groups = feature_groups(columns, cross_event=True)
    pooled = pd.concat([d.frame for d in train])
    out = {}
    for name, cols in groups.items():
        out[name] = _fit_predict(kind, pooled[cols], pooled[target].to_numpy(), test.frame[cols])
    return out


def bootstrap_delta(
    obs: np.ndarray, pred_a: np.ndarray, pred_am: np.ndarray, blocks: np.ndarray, n_boot: int, rng
) -> np.ndarray:
    """Block-bootstrap distribution of the difference in Spearman rho between A+M and A."""
    unique, inverse = np.unique(blocks, return_inverse=True)
    members = [np.flatnonzero(inverse == k) for k in range(len(unique))]
    deltas = np.empty(n_boot)
    for r in range(n_boot):
        rows = np.concatenate([members[k] for k in rng.integers(0, len(unique), len(unique))])
        deltas[r] = spearman(pred_am[rows], obs[rows]) - spearman(pred_a[rows], obs[rows])
    return deltas


def citywide_shock_gate(event_id: str, panel: str = "1000m", metric: Optional[str] = None) -> Dict[str, Any]:
    """Citywide shock gate: share of units with absolute shock/cumulative loss z > 2 above the placebo p95.

    ``metric=None`` uses ``shock_loss`` when available (addendum 11, D5); ``metric="cumulative_loss"`` is the gate as
    pre-registered in section 3, reported alongside it (addendum 11.5).
    """
    summary = json.loads((GRID / "targets" / event_id / panel / "summary.json").read_text(encoding="utf-8"))
    placebo = summary["placebo"]
    if placebo.get("status") != "ok":
        return {"passed": False, "reason": placebo.get("status")}
    if metric is None:
        metric = "shock_loss" if "shock_loss_share_z2_event" in placebo else "cumulative_loss"
    if f"{metric}_share_z2_event" not in placebo:
        return {"passed": False, "metric": metric, "reason": f"{metric} shares not in the summary"}
    event_share = placebo[f"{metric}_share_z2_event"]
    p95 = float(np.quantile(placebo[f"{metric}_share_z2_placebo"], 0.95))
    return {"passed": bool(event_share > p95), "metric": metric, "event_share": event_share, "placebo_p95": p95}


def decide(lo: float, hi: float) -> str:
    """Decision of the original interval criterion: supported, not supported or inconclusive."""
    if lo > 0:
        return "supported"
    if hi < 0.02:
        return "not_supported"
    return "inconclusive"


def holm(pvalues: Dict[str, float]) -> Dict[str, float]:
    """Holm-Bonferroni adjusted p-values. A NaN p-value (a test without any finite replicate) stays NaN; it still
    counts among the ``m`` tests, so that it cannot make the others look stronger."""
    items = sorted(((k, p) for k, p in pvalues.items() if np.isfinite(p)), key=lambda kv: kv[1])
    m, running, out = len(pvalues), 0.0, {k: float("nan") for k, p in pvalues.items() if not np.isfinite(p)}
    for i, (key, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[key] = running
    return out


def one_sided_p(replicates: np.ndarray) -> float:
    """Share of finite bootstrap replicates with delta <= 0 (NaN without any). A replicate whose Spearman rho is
    undefined (NaN) carries no evidence either way, so it is left out instead of being counted as delta > 0."""
    finite = np.asarray(replicates, dtype=float)
    finite = finite[np.isfinite(finite)]
    return float(np.mean(finite <= 0)) if len(finite) else float("nan")


@dataclass
class EvaluationConfig:
    """Which events to train and evaluate on, in calibration or test mode, and with which models and targets."""

    mode: str = "calibration"  # or "test"
    panel: str = "1000m"
    train_events: Sequence[str] = ()
    eval_events: Sequence[str] = ()
    event_groups: Dict[str, str] = field(default_factory=dict)  # event -> group (events <= 10 days apart)
    n_boot: int = N_BOOT
    models: Sequence[str] = ("lightgbm", "ridge")
    targets: Sequence[str] = TARGETS
    bundle: Any = None  # data bundle for unit coordinates (default: the local Beijing bundle)


def evaluate(config: EvaluationConfig, output_dir: Optional[Path] = None) -> Dict[str, Any]:
    """Runs H-A1 and H-A2 for every model and target of ``config`` and writes per-event and summary results."""
    rng = np.random.default_rng(SEED)
    gates = {e: citywide_shock_gate(e, config.panel) for e in config.eval_events}
    if config.mode == "test":  # events without a detectable citywide shock are reported but not tested
        config.eval_events = [e for e in config.eval_events if gates[e]["passed"]]
    events = set(config.train_events) | set(config.eval_events)
    data = {e: load_event_data(e, config.panel, bundle=config.bundle) for e in events}
    rows: List[Dict[str, Any]] = []
    replicate_store: Dict[tuple, List[np.ndarray]] = {}
    for hypothesis in ("H-A1", "H-A2"):
        for kind in config.models:
            for target in config.targets:
                for event in config.eval_events:
                    if target not in data[event].frame:
                        continue
                    test = subset_for_target(data[event], target)
                    if hypothesis == "H-A1":
                        preds = within_event_predictions(test, target, kind)
                    else:
                        group = config.event_groups.get(event, event)
                        train = [
                            subset_for_target(data[e], target)
                            for e in config.train_events
                            if config.event_groups.get(e, e) != group and target in data[e].frame
                        ]
                        if not train:
                            continue
                        preds = cross_event_predictions(train, test, target, kind)
                    obs = test.frame[target].to_numpy()
                    blocks = spatial_blocks(test.frame)
                    deltas = bootstrap_delta(obs, preds["A"], preds["A+M"], blocks, config.n_boot, rng)
                    replicate_store.setdefault((hypothesis, kind, target), []).append(deltas)
                    xy = test.frame[["x_km", "y_km"]].to_numpy()
                    row = {"hypothesis": hypothesis, "model": kind, "target": target, "event": event, "units": len(obs)}
                    for name in ("A", "A+M"):
                        p = preds[name]
                        ok = np.isfinite(p)
                        resid = obs[ok] - p[ok]
                        row[f"rho_{name}"] = spearman(p, obs)
                        row[f"r2_{name}"] = float(1 - np.sum(resid**2) / np.sum((obs[ok] - obs[ok].mean()) ** 2))
                        row[f"top10_{name}"] = top_decile_hit_rate(p[ok], obs[ok])
                        row[f"moran_resid_{name}"] = morans_i(resid, xy[ok])
                    row["delta_rho"] = row["rho_A+M"] - row["rho_A"]
                    rows.append(row)
    per_event = pd.DataFrame(rows)
    tests = {}
    pvalues = {}
    for key, reps in replicate_store.items():
        stacked = np.vstack(reps)
        finite_events = np.isfinite(stacked).sum(axis=0)
        with np.errstate(invalid="ignore"):  # a replicate undefined in every event stays NaN
            mean_delta = np.nansum(stacked, axis=0) / np.where(finite_events > 0, finite_events, np.nan)
        finite = np.isfinite(mean_delta)
        lo, hi = np.quantile(mean_delta[finite], [0.025, 0.975]) if finite.any() else (np.nan, np.nan)
        label = "|".join(key)
        pvalues[label] = one_sided_p(mean_delta)
        point = per_event[(per_event.hypothesis == key[0]) & (per_event.model == key[1]) & (per_event.target == key[2])]
        tests[label] = {
            "hypothesis": key[0],
            "model": key[1],
            "target": key[2],
            "events": len(reps),
            "mean_delta_rho": float(point["delta_rho"].mean()),
            "ci95": [float(lo), float(hi)],
            "p_one_sided": pvalues[label],
            "replicates_used": int(finite.sum()),
            "decision": decide(lo, hi),
            "primary": key == PRIMARY,
        }
    for label, p_adj in holm(pvalues).items():
        tests[label]["p_holm"] = p_adj
    result = {
        "mode": config.mode,
        "panel": config.panel,
        "train_events": list(config.train_events),
        "eval_events": list(config.eval_events),
        "note": "calibration mode is development-only; its outcomes are diagnostics, not evidence"
        if config.mode == "calibration"
        else "pre-registered test run",
        "citywide_shock_gate": gates,
        "tests": tests,
    }
    if output_dir is not None:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        per_event.to_csv(output_dir / "per_event.csv", index=False)
        (output_dir / "summary.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


GROUP_GAP_DAYS = 10  # events at most this many days apart share placebo days, so they share a group


def event_groups(onsets: Dict[str, Any], max_gap_days: int = GROUP_GAP_DAYS) -> Dict[str, str]:
    """Event -> group id, chaining events in time order: an event at most ``max_gap_days`` after the previous one joins
    its group. Events this close share most placebo (host) days, so a held-out fold must hold out the whole group."""
    groups, current, last = {}, 0, None
    for event in sorted(onsets, key=lambda e: onsets[e]):
        if last is not None and (onsets[event] - onsets[last]).days > max_gap_days:
            current += 1
        groups[event] = f"group{current}"
        last = event
    return groups


def registry_event_groups(
    event_ids: Optional[Sequence[str]] = None, max_gap_days: int = GROUP_GAP_DAYS, bundle=None
) -> Dict[str, str]:
    """``event_groups`` of registered events (all of them, or ``event_ids``), from their onsets in the registry."""
    from urban_resilience.data import default_beijing_bundle

    wanted = None if event_ids is None else set(event_ids)
    registered = (bundle or default_beijing_bundle()).events.load_events(eligible_only=False)
    onsets = {e.event_id: e.onset for e in registered if wanted is None or e.event_id in wanted}
    if wanted is not None and wanted - set(onsets):
        raise KeyError(f"Events not in the registry: {sorted(wanted - set(onsets))}")
    return event_groups(onsets, max_gap_days)


def calibration_config(
    panel: str = "1000m", n_boot: int = N_BOOT, event_ids: Optional[Sequence[str]] = None, bundle=None
) -> EvaluationConfig:
    """Evaluation over the calibration events (``bundle.calibration_events``, or ``event_ids``), grouping events at
    most 10 days apart (``event_groups``)."""
    from urban_resilience.data import default_beijing_bundle

    data_bundle = bundle or default_beijing_bundle()
    loaded = data_bundle.events.load_events()
    allowed = set(data_bundle.calibration_events) if event_ids is None else set(event_ids)
    events = [e.event_id for e in loaded if e.event_id in allowed]
    groups = event_groups({e.event_id: e.onset for e in loaded if e.event_id in allowed})
    return EvaluationConfig("calibration", panel, events, events, groups, n_boot, bundle=bundle)


def _feature_context(panel_name: str, bundle=None) -> Dict[str, Any]:
    """Everything build_event_features needs for one panel (mirrors features.run_phase3)."""
    from urban_resilience.data import default_beijing_bundle
    from urban_resilience.grid.events import wet_dates

    data_bundle = bundle or default_beijing_bundle(grid_root=GRID)
    panel = data_bundle.load_panel(panel_name)
    static = data_bundle.load_static(panel_name, panel.unit_ids)
    year = int(panel.timestamps[0].year) if len(panel.timestamps) else None
    precip = data_bundle.load_precip(year=year)
    return {
        "panel": panel,
        "static": static,
        "precip": precip,
        "wet": wet_dates(precip.city_daily(), city_mm=2.0, point_mm=10.0),
        "holidays": data_bundle.calendar.holiday_dates(),
        "adjusted": data_bundle.calendar.adjusted_workdays(),
    }


def _context_for_event(ctx: Dict[str, Any], spec, bundle=None) -> Dict[str, Any]:
    """``ctx`` with the rainfall product (and its wet days) of ``spec``'s own period.

    ``_feature_context`` picks the product by the panel's first year; a panel spanning the calibration and test
    periods would otherwise give test events the calibration product, whose empty slice reads as a dry event.
    """
    from urban_resilience.data import default_beijing_bundle, require_precip_coverage
    from urban_resilience.grid.events import wet_dates

    try:
        require_precip_coverage(ctx["precip"], spec.onset, spec.shock_end)
        return ctx
    except ValueError:
        pass
    data_bundle = bundle or default_beijing_bundle(grid_root=GRID)
    precip = data_bundle.precip_covering(spec.onset, spec.shock_end)
    return {**ctx, "precip": precip, "wet": wet_dates(precip.city_daily(), city_mm=2.0, point_mm=10.0)}


def placebo_benchmark(
    event_id: str,
    panel_name: str = "1000m",
    metric: str = "cumulative_loss",
    kind: str = "lightgbm",
    context: Optional[Dict[str, Any]] = None,
    window: str = "full",
    standardised: bool = False,
    bundle=None,
) -> Dict[str, Any]:
    """H-A1 delta-rho on placebo windows, to compare with the event's delta-rho.

    Each placebo's pseudo-target is built exactly like the event target: its metric minus the mean of the other
    placebos (``excess_``), optionally divided by the shrunk placebo s.d. (``std_excess_``), for the full shock
    window or the rain-peak window (``peak_``). Features are cut 24 h before the placebo onset. If mobility features
    improve placebo predictions as much as event predictions, the gain reflects ordinary unit structure.
    """
    from urban_resilience.grid.features import build_event_features
    from urban_resilience.data import default_beijing_bundle
    from urban_resilience.grid.targets import load_targets, peak_spec, shrunk_standardised_excess

    data_bundle = bundle or default_beijing_bundle(grid_root=GRID)
    spec = {e.event_id: e for e in data_bundle.events.load_events()}[event_id]
    ctx = _context_for_event(context or _feature_context(panel_name, data_bundle), spec, data_bundle)
    prefix = "peak_" if window == "peak" else ""
    target = f"{prefix}{'std_excess_' if standardised else 'excess_'}{metric}"
    event = load_event_data(event_id, panel_name, bundle=data_bundle)
    if target not in event.frame:
        return {"event": event_id, "target": target, "status": "target_unavailable"}
    event = subset_for_target(event, target)
    stack_name = "placebo_metrics_peak.npz" if window == "peak" else "placebo_metrics.npz"
    stack_file = np.load(GRID / "targets" / event_id / panel_name / stack_name, allow_pickle=False)
    unit_ids = stack_file["unit_ids"].astype(str)
    stack = stack_file[metric]
    onsets = [pd.Timestamp(str(o)) for o in stack_file["onsets"]]
    reference = peak_spec(spec, ctx["precip"].city_hourly()) if window == "peak" else spec
    volume = load_targets(event_id, panel_name)["expected_mean"].reindex(unit_ids).to_numpy()
    deltas = []
    for k, onset in enumerate(onsets):
        others = np.delete(stack, k, axis=0)
        with np.errstate(all="ignore"):
            values = (
                shrunk_standardised_excess(stack[k], others, volume)
                if standardised
                else stack[k] - np.nanmean(others, axis=0)
            )
        pseudo = pd.Series(values, index=unit_ids)
        placebo_spec = spec.shifted(onset - reference.onset, f"__placebo{k}")
        features = build_event_features(
            ctx["panel"],
            placebo_spec,
            static=ctx["static"],
            precip=ctx["precip"],
            wet_dates=ctx["wet"],
            holiday_dates=ctx["holidays"],
            adjusted_workdays=ctx["adjusted"],
        )
        frame = features.join(pseudo.rename(target), how="inner").join(event.frame[["x_km", "y_km"]], how="inner")
        frame = frame[frame.index.isin(event.frame.index)]
        frame = frame[np.isfinite(frame[target].to_numpy(dtype=float))]
        preds = within_event_predictions(
            EventData(f"{event_id}{placebo_spec.event_id}", frame, list(features.columns)), target, kind
        )
        obs = frame[target].to_numpy()
        deltas.append(spearman(preds["A+M"], obs) - spearman(preds["A"], obs))
    event_preds = within_event_predictions(event, target, kind)
    obs = event.frame[target].to_numpy()
    event_delta = spearman(event_preds["A+M"], obs) - spearman(event_preds["A"], obs)
    deltas_arr = np.asarray(deltas)
    return {
        "event": event_id,
        "target": target,
        "metric": metric,
        "model": kind,
        "event_delta_rho": event_delta,
        "event_rho_A": spearman(event_preds["A"], obs),
        "event_rho_AM": spearman(event_preds["A+M"], obs),
        "placebo_delta_rho": deltas,
        "placebo_mean": float(np.nanmean(deltas_arr)) if len(deltas) else float("nan"),
        "placebo_max": float(np.nanmax(deltas_arr)) if len(deltas) else float("nan"),
        "event_minus_placebo_mean": float(event_delta - np.nanmean(deltas_arr)) if len(deltas) else float("nan"),
        "event_rank_share": float(np.mean(deltas_arr >= event_delta)) if len(deltas) else float("nan"),
    }


def combined_placebo_test(benchmarks: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Placebo-benchmarked H-A1 decision across events.

    Per event, p_k = (1 + #placebos with delta-rho >= event delta-rho) / (1 + n_placebos); events are combined with
    Fisher's method. Supported when the combined p < 0.05 and the mean event-minus-placebo delta-rho is > 0.
    """
    from scipy.stats import chi2

    # benchmarks without placebo results (e.g. status "target_unavailable") carry neither key and are not usable
    usable = [
        b
        for b in benchmarks
        if len(b.get("placebo_delta_rho", ())) >= 3 and np.isfinite(b.get("event_delta_rho", np.nan))
    ]
    if not usable:
        return {"decision": "inconclusive", "reason": "no event with >= 3 placebos"}
    p_values = []
    for b in usable:
        placebo = np.asarray(b["placebo_delta_rho"], dtype=float)
        placebo = placebo[np.isfinite(placebo)]
        p_values.append((1 + np.sum(placebo >= b["event_delta_rho"])) / (1 + len(placebo)))
    statistic = -2 * np.sum(np.log(p_values))
    combined = float(chi2.sf(statistic, 2 * len(p_values)))
    mean_excess = float(np.mean([b["event_minus_placebo_mean"] for b in usable]))
    decision = (
        "supported"
        if (combined < 0.05 and mean_excess > 0)
        else ("not_supported" if mean_excess <= 0 else "inconclusive")
    )
    return {
        "events": len(usable),
        "per_event_p": p_values,
        "fisher_p": combined,
        "mean_event_minus_placebo": mean_excess,
        "decision": decision,
    }
