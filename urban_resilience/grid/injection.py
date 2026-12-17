"""Semi-synthetic test of mechanism diagnosis (framework B, experiment E3): known mechanisms on ordinary days.

Real events carry no mechanism labels, so diagnosis is scored where the answer is known by construction:

1. **Host windows** are an event's placebo windows -- ordinary dry days at the event's clock time, the same windows
   (and the same exclusions) the targets use.
2. One host window becomes the **pseudo-event**: known mechanisms are injected into its observed inflow. The other
   host windows, untouched, are its ordinary-day null, exactly as the placebos are for a real event.
3. Evidence is recomputed by the code used for real events (``response.series_response``, placebo z and excess,
   ``targets.shrunk_standardised_excess``, the event-level identifiability rule). The rain field and land use are the
   real event's, so a local loss is labelled exposure or sensitivity by real rain, as the rule tree would read it.

Injected per pseudo-event (seeded): a citywide factor ``c`` on every area during the shock, cycling through
``CITY_FACTORS``; then in ``TREATED_SHARE`` of the areas an extra loss ``L`` (from ``EXTRA_LOSS``) of one of three kinds:

* *local*: nothing else -- truth ``local_exposure_loss`` when the area's real rain is >= ``EXPOSURE_RATIO`` x the city
  mean, otherwise ``functional_sensitivity_loss``;
* *redistribution*: a share ``s`` (``SHIFT_RANGE``) of the persons lost reappears in untreated neighbours (the 8 nearest
  within 2 km, by expected volume) in the same hours;
* *postponement*: a share ``s`` reappears in the area during the 24 hours after the shock.

Untreated areas are ``no_notable_effect`` when ``c == 0`` and ``citywide_avoidance`` otherwise. Areas receiving
redistributed persons are not scored (their truth is neither). Detection failures count as errors: the test measures
measurement and reasoning together, and accuracy is reported by effect size.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import warnings
import zlib

import numpy as np
import pandas as pd

from urban_resilience.grid.mechanism_agent import (
    EXPOSURE_RATIO,
    MECHANISMS,
    AreaCase,
    event_identifiability,
    load_batch_records,
    run_policy_batch,
    sample_areas,
    scored_records,
    tool_features,
)
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import (
    PRIMARY,
    EventSpec,
    ResponseResult,
    _share_above,
    city_shock_loss,
    city_z,
    compute_response,
    placebo_specs,
    series_response,
)

CITY_FACTORS = (0.0, 0.1, 0.25)
EXTRA_LOSS = (0.1, 0.2, 0.4)
TREATED_SHARE = 0.3
SHIFT_RANGE = (0.6, 1.0)  # clearly above the 0.5 reference, so the truth is not borderline by construction
KINDS = ("local", "redistribution", "postponement")
NEIGHBOURS, RADIUS_KM, ADAPT_HOURS = 8, 2.0, 24  # as in response.four_r_metrics
NOT_SCORED = ("receiver", "not_scored")
# the evidence the mechanism tools read (keeps tens of thousands of cases small)
EVIDENCE_KEYS = (
    "identifiable",
    "supported_share",
    "expected_mean",
    "shock_loss",
    "std_excess_shock_loss",
    "excess_rel_shock_loss",
    "rel_shock_loss_z",
    "e_rain_total_mm",
    "neighbour_absorption",
    "neighbour_gain",
    "neighbour_gain_z",
    "rebound_ratio",
    "rebound_gain",
    "rebound_gain_z",
    "b_euluc_residential_share",
    "b_euluc_commercial_share",
    "b_euluc_industrial_share",
    "b_euluc_public_share",
    "b_euluc_green_share",
    "b_euluc_mix_entropy",
)


@dataclass
class HostWindows:
    """An event's placebo windows with their uninjected metrics: the hosts of the pseudo-events."""

    event_id: str
    panel: GridPanel
    results: List[ResponseResult]  # one per host window, uninjected
    stacks: Dict[str, np.ndarray]  # PRIMARY metric -> (P, N), uninjected


def host_windows(panel: GridPanel, spec: EventSpec, exclude_dates, max_weeks: int = 16) -> HostWindows:
    """The event's placebo windows and their metrics, selected exactly as in ``response.placebo_test``."""
    exclude = {pd.Timestamp(d).date() for d in exclude_dates}
    exclude.update(spec.window(panel.timestamps.tz).date)
    results = []
    for placebo in placebo_specs(panel, spec, exclude, max_weeks):
        result = compute_response(panel, placebo, exclude_dates=exclude)
        if np.isfinite(result.metrics["drop"].to_numpy()).mean() >= 0.5:
            results.append(result)
    stacks = {m: np.vstack([r.metrics[m].to_numpy() for r in results]) for m in PRIMARY} if results else {}
    return HostWindows(spec.event_id, panel, results, stacks)


def load_hosts(event_id: str, scale_m: int = 2000, bundle=None) -> HostWindows:
    """Host windows with the exclusions of ``targets.build_event_targets`` (wet days, events, holidays)."""
    from urban_resilience.data import default_beijing_bundle

    data_bundle = bundle or default_beijing_bundle()
    all_events = data_bundle.events.load_events(eligible_only=False)
    spec = next(e for e in all_events if e.event_id == event_id)
    blocked = data_bundle.blocked_dates(all_events)  # as targets.run_phase2: each period's own rainfall product
    exclude = set(pd.Timestamp(d) for d in blocked) | set(data_bundle.calendar.calendar_exclusions(holiday_pad_days=1))
    own = {pd.Timestamp(d) for d in spec.window(spec.onset.tz).date}
    return host_windows(data_bundle.load_panel(f"{scale_m}m"), spec, (exclude - own) | own)


def _neighbours(cells: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    from scipy.spatial import cKDTree

    xy = cells[["x_km", "y_km"]].to_numpy()
    k = min(NEIGHBOURS + 1, len(xy))
    dist, idx = cKDTree(xy).query(xy, k=k, distance_upper_bound=RADIUS_KM)
    return dist[:, 1:], idx[:, 1:]


def inject(
    result: ResponseResult,
    cells: pd.DataFrame,
    rain_ratio: np.ndarray,
    city_factor: float,
    rng: np.random.Generator,
    treated_share: float = TREATED_SHARE,
    extra_loss: Sequence[float] = EXTRA_LOSS,
    kinds: Sequence[str] = KINDS,
) -> Tuple[np.ndarray, pd.DataFrame]:
    """Injected observed series (H, N) and the per-area truth for one host window."""
    observed = result.observed.copy()
    original = np.nan_to_num(result.observed)
    expected = np.nan_to_num(result.expected)
    onset = result.spec.pre_hours
    end = onset + result.spec.shock_hours
    n = observed.shape[1]
    identifiable = result.metrics["identifiable"].to_numpy(bool)
    eligible = np.flatnonzero(identifiable & np.isfinite(rain_ratio))
    treated = np.sort(rng.choice(eligible, size=int(round(treated_share * len(eligible))), replace=False))
    kinds = rng.permutation(np.resize(np.array(kinds), len(treated)))
    extra = rng.choice(np.asarray(extra_loss, float), size=len(treated))
    shift = rng.uniform(*SHIFT_RANGE, size=len(treated))
    dist, idx = _neighbours(cells)
    is_treated = np.zeros(n, bool)
    is_treated[treated] = True

    observed[onset:end] *= 1.0 - city_factor
    kind = np.full(n, "", dtype=object)
    loss = np.zeros(n)
    share = np.full(n, np.nan)
    receiver = np.zeros(n, bool)
    for i, k, size, s in zip(treated, kinds, extra, shift):
        lost = original[onset:end, i] * size  # persons removed per shock hour
        observed[onset:end, i] -= lost
        if k == "redistribution":
            valid = np.isfinite(dist[i])
            j = idx[i, valid]
            j = j[~is_treated[j]]
            if len(j) == 0:
                k = "local"  # nowhere to go without contaminating another treated area
            else:
                weight = expected[onset:end, j].sum(axis=0)
                weight = weight / weight.sum() if weight.sum() > 0 else np.full(len(j), 1.0 / len(j))
                observed[onset:end, j] += s * lost[:, None] * weight[None, :]
                receiver[j] = True
        elif k == "postponement":
            post = slice(end, min(end + ADAPT_HOURS, observed.shape[0]))
            profile = expected[post, i]
            profile = (
                profile / profile.sum() if profile.sum() > 0 else np.full(len(profile), 1.0 / max(len(profile), 1))
            )
            observed[post, i] += s * lost.sum() * profile
        kind[i], loss[i] = k, size
        share[i] = s if k != "local" else np.nan

    truth = np.full(n, "citywide_avoidance" if city_factor > 0 else "no_notable_effect", dtype=object)
    local = kind == "local"
    exposed = np.nan_to_num(rain_ratio, nan=-1.0) >= EXPOSURE_RATIO
    truth[local & exposed] = "local_exposure_loss"
    truth[local & ~exposed] = "functional_sensitivity_loss"
    truth[kind == "redistribution"] = "redistribution"
    truth[kind == "postponement"] = "postponement"
    truth[receiver & ~is_treated] = "receiver"
    truth[~identifiable] = "not_scored"
    frame = pd.DataFrame(
        {
            "truth": truth,
            "kind": kind,
            "extra_loss": loss,
            "shift_share": share,
            "city_factor": city_factor,
            "rain_ratio": rain_ratio,
        },
        index=pd.Index(result.unit_ids, name="area_id"),
    )
    return observed, frame


def pseudo_event_evidence(hosts: HostWindows, k: int, observed: np.ndarray) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Evidence table and event-level summary (E1 flags, city-level shock loss and its z) for host window ``k``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # metrics that are NaN on every host window
        return _pseudo_event_evidence(hosts, k, observed)


def _pseudo_event_evidence(hosts: HostWindows, k: int, observed: np.ndarray) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    from urban_resilience.grid.targets import STANDARDISED, shrunk_standardised_excess

    base = hosts.results[k]
    res = series_response(hosts.panel, base.spec, observed, base.expected)
    rest = [j for j in range(len(hosts.results)) if j != k]
    columns: Dict[str, np.ndarray] = {}
    placebo: Dict[str, Any] = {}
    volume = res.metrics["expected_mean"].to_numpy()
    for m in PRIMARY:
        stack = hosts.stacks[m][rest]
        value = res.metrics[m].to_numpy()
        with np.errstate(all="ignore"):
            mean, sd = np.nanmean(stack, axis=0), np.nanstd(stack, axis=0, ddof=1)
            columns[f"{m}_z"] = (value - mean) / np.where(sd > 0, sd, np.nan)
        columns[f"excess_{m}"] = value - mean
        loo = []
        for jj in range(len(rest)):
            others = np.delete(stack, jj, axis=0)
            with np.errstate(all="ignore"):
                sd_o = np.nanstd(others, axis=0, ddof=1)
                loo.append(
                    _share_above((stack[jj] - np.nanmean(others, axis=0)) / np.where(sd_o > 0, sd_o, np.nan), 2.0)
                )
        placebo[f"{m}_share_z2_event"] = _share_above(columns[f"{m}_z"], 2.0)
        placebo[f"{m}_share_z2_placebo"] = loo
    for m in STANDARDISED:
        columns[f"std_excess_{m}"] = shrunk_standardised_excess(
            res.metrics[m].to_numpy(), hosts.stacks[m][rest], volume
        )
    table = res.metrics.join(pd.DataFrame(columns, index=res.metrics.index))
    city = city_shock_loss(res)
    event = {
        "identifiable_metrics": event_identifiability({"placebo": placebo}),
        "city_shock_loss": city,
        "city_shock_loss_z": city_z(city, [city_shock_loss(hosts.results[j]) for j in rest]),
    }
    return table, event


def _features(event_id: str, scale_m: int) -> pd.DataFrame:
    from urban_resilience.config import ProjectPaths

    path = ProjectPaths.OUTPUTS_DIR / "grid" / "features" / event_id / f"{scale_m}m" / "features.csv"
    return pd.read_csv(path, index_col="unit_id", dtype={"unit_id": str})


def semi_synthetic_cases(
    hosts: HostWindows,
    features: pd.DataFrame,
    seed: int = 0,
    city_factors: Sequence[float] = CITY_FACTORS,
    windows: Optional[Sequence[int]] = None,
    text_context: Optional[Dict[str, Dict[str, Any]]] = None,
    **inject_options: Any,
) -> Tuple[Dict[str, List[AreaCase]], pd.DataFrame]:
    """Cases per pseudo-event id and the truth table; one pseudo-event per host window (or ``windows``)."""
    rain = (
        features["e_rain_total_mm"].reindex(hosts.panel.unit_ids).to_numpy(float)
        if "e_rain_total_mm" in features
        else np.full(len(hosts.panel.unit_ids), np.nan)
    )
    city_rain = float(np.nanmean(rain)) if np.isfinite(rain).any() else float("nan")
    ratio = rain / city_rain if city_rain > 0 else np.full_like(rain, np.nan)
    keep = [c for c in features.columns if c.startswith(("b_euluc_", "e_rain_"))]
    static = features[keep].reindex(hosts.panel.unit_ids)
    cases: Dict[str, List[AreaCase]] = {}
    truths = []
    placebos = len(hosts.results) - 1
    for k in range(len(hosts.results)) if windows is None else windows:
        rng = np.random.default_rng([seed, zlib.crc32(hosts.event_id.encode()), k])
        factor = city_factors[k % len(city_factors)]
        observed, truth = inject(hosts.results[k], hosts.panel.cells, ratio, factor, rng, **inject_options)
        table, event = pseudo_event_evidence(hosts, k, observed)
        flags = event["identifiable_metrics"]
        table = table.join(static)
        pseudo_id = f"{hosts.event_id}__synthetic{k:02d}"
        context = {
            "event_id": pseudo_id,
            "city_rain_total_mm": city_rain,
            "placebos": placebos,
            "city_shock_loss": event["city_shock_loss"],
            "city_shock_loss_z": event["city_shock_loss_z"],
        }
        rows = []
        for area_id, row in table.iterrows():
            evidence = {
                c: (bool(row[c]) if isinstance(row[c], (bool, np.bool_)) else float(row[c]))
                for c in EVIDENCE_KEYS
                if c in row.index
            }
            area_context = {**context, **text_context.get(str(area_id), {})} if text_context else context
            rows.append(AreaCase(str(area_id), pseudo_id, evidence, area_context))
        cases[pseudo_id] = rows
        truth = truth.assign(
            event_id=pseudo_id,
            host_event=hosts.event_id,
            city_shock_loss_z=event["city_shock_loss_z"],
            **{f"event_identifiable_{m}": v for m, v in flags.items()},
        )
        truths.append(truth.reset_index())
    return cases, pd.concat(truths, ignore_index=True) if truths else pd.DataFrame()


# ---------------------------------------------------------------------------------------------------------------
# scoring
# ---------------------------------------------------------------------------------------------------------------

TRUTH_CLASSES = tuple(m for m in MECHANISMS if m != "unidentifiable")


def _macro_f1(truth: np.ndarray, pred: np.ndarray, classes: Sequence[str]) -> float:
    scores = []
    for c in classes:
        tp = np.sum((truth == c) & (pred == c))
        fp = np.sum((truth != c) & (pred == c))
        fn = np.sum((truth == c) & (pred != c))
        if tp + fn == 0:
            continue  # class absent from the truth of this sample
        scores.append(2 * tp / (2 * tp + fp + fn) if tp + fp + fn > 0 else 0.0)
    return float(np.mean(scores)) if scores else float("nan")


def score(diagnoses: pd.DataFrame, truth: pd.DataFrame) -> Dict[str, Any]:
    """Accuracy, macro-F1 (abstentions count as wrong), coverage, recall per class and by effect size."""
    merged = truth[~truth["truth"].isin(NOT_SCORED)].merge(
        diagnoses[["event_id", "area_id", "mechanism"]], on=["event_id", "area_id"], how="inner"
    )
    if merged.empty:
        return {"cases": 0}
    t, p = merged["truth"].to_numpy(object), merged["mechanism"].to_numpy(object)
    answered = p != "unidentifiable"
    out: Dict[str, Any] = {
        "cases": int(len(merged)),
        "pseudo_events": int(merged["event_id"].nunique()),
        "accuracy": float(np.mean(t == p)),
        "macro_f1": _macro_f1(t, p, TRUTH_CLASSES),
        "coverage": float(answered.mean()),
        "selective_accuracy": float(np.mean(t[answered] == p[answered])) if answered.any() else float("nan"),
        "false_alarm_rate": float(
            np.mean(~np.isin(p[t == "no_notable_effect"], ("no_notable_effect", "unidentifiable")))
        )
        if (t == "no_notable_effect").any()
        else float("nan"),
        "recall": {c: float(np.mean(p[t == c] == c)) for c in TRUTH_CLASSES if (t == c).any()},
        "support": {c: int(np.sum(t == c)) for c in TRUTH_CLASSES if (t == c).any()},
    }
    treated = merged["extra_loss"] > 0
    out["recall_by_extra_loss"] = {
        f"{size:g}": float(np.mean((t == p)[treated & (merged["extra_loss"] == size)]))
        for size in sorted(merged.loc[treated, "extra_loss"].unique())
    }
    out["accuracy_by_city_factor"] = {
        f"{c:g}": float(np.mean((t == p)[merged["city_factor"] == c])) for c in sorted(merged["city_factor"].unique())
    }
    out["confusion"] = pd.crosstab(merged["truth"], merged["mechanism"]).to_dict()
    return out


def paired_bootstrap(
    diag_a: pd.DataFrame, diag_b: pd.DataFrame, truth: pd.DataFrame, n_boot: int = 1000, seed: int = 0
) -> Dict[str, float]:
    """Macro-F1(a) - macro-F1(b), resampling pseudo-events (areas within one pseudo-event are not independent)."""
    scored = truth[~truth["truth"].isin(NOT_SCORED)]
    m = scored.merge(diag_a[["event_id", "area_id", "mechanism"]], on=["event_id", "area_id"]).merge(
        diag_b[["event_id", "area_id", "mechanism"]], on=["event_id", "area_id"], suffixes=("_a", "_b")
    )
    groups = {e: g for e, g in m.groupby("event_id")}
    ids = list(groups)
    rng = np.random.default_rng(seed)

    def diff(frame):
        t = frame["truth"].to_numpy(object)
        return _macro_f1(t, frame["mechanism_a"].to_numpy(object), TRUTH_CLASSES) - _macro_f1(
            t, frame["mechanism_b"].to_numpy(object), TRUTH_CLASSES
        )

    point = diff(m)
    boots = [diff(pd.concat([groups[e] for e in rng.choice(ids, size=len(ids), replace=True)])) for _ in range(n_boot)]
    lo, hi = np.nanpercentile(boots, [2.5, 97.5])
    return {
        "delta_macro_f1": float(point),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "pseudo_events": len(ids),
        "cases": int(len(m)),
    }


# ---------------------------------------------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------------------------------------------


def run_semi_synthetic(
    event_ids: Sequence[str],
    policies: Dict[str, Callable[[], Any]],
    out_dir: Path,
    scale_m: int = 1000,
    seed: int = 0,
    workers: int = 4,
    sample: Optional[pd.DataFrame] = None,
    reference: str = "fixed_order",
    n_boot: int = 1000,
    save_features: bool = True,
) -> Dict[str, Any]:
    """Builds the pseudo-events of each host event, runs every policy (resumable JSON lines), scores them.

    ``sample`` (``event_id``, ``area_id``) restricts the runs, e.g. to a stratified sample for a costly LLM policy;
    every policy is then scored on the same cases. Each policy is compared with ``reference`` by a paired bootstrap
    over pseudo-events.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    truths, feature_frames = [], []
    for event_id in event_ids:
        hosts = load_hosts(event_id, scale_m)
        cases, truth = semi_synthetic_cases(hosts, _features(event_id, scale_m), seed=seed)
        truths.append(truth)
        if save_features:
            scored = truth.loc[~truth["truth"].isin(NOT_SCORED), ["event_id", "area_id"]]
            keep = set(map(tuple, scored.to_numpy()))
            rows = [
                {"event_id": c.event_id, "area_id": c.area_id, **tool_features(c)}
                for group in cases.values()
                for c in group
                if (c.event_id, c.area_id) in keep
            ]
            feature_frames.append(pd.DataFrame(rows))
        areas = None
        if sample is not None:
            areas = sample_areas(sample[sample["event_id"].isin(cases)])
        for name, make in policies.items():
            run_policy_batch(
                list(cases),
                make,
                out_dir / f"{name}.jsonl",
                workers=workers,
                areas=areas,
                case_source=lambda e, memory, cases=cases: cases[e],
            )
        del cases, hosts
    truth = pd.concat(truths, ignore_index=True)
    truth.to_csv(out_dir / "truth.csv", index=False)
    if save_features:
        pd.concat(feature_frames, ignore_index=True).to_csv(out_dir / "tool_features.csv.gz", index=False)
    if sample is not None:
        truth = truth.merge(sample[["event_id", "area_id"]], on=["event_id", "area_id"])
    diagnoses = {}
    for name in policies:
        records = pd.DataFrame(list(load_batch_records(out_dir / f"{name}.jsonl").values()))
        diagnoses[name] = scored_records(records)  # a case without an answer counts as a failure
    report: Dict[str, Any] = {
        "seed": seed,
        "scale_m": scale_m,
        "host_events": list(event_ids),
        "design": {
            "city_factors": CITY_FACTORS,
            "extra_loss": EXTRA_LOSS,
            "treated_share": TREATED_SHARE,
            "shift_range": SHIFT_RANGE,
        },
        "truth_counts": truth["truth"].value_counts().to_dict(),
        "policies": {n: score(d, truth) for n, d in diagnoses.items()},
    }
    if reference in diagnoses:
        report["versus_" + reference] = {
            n: paired_bootstrap(d, diagnoses[reference], truth, n_boot=n_boot)
            for n, d in diagnoses.items()
            if n != reference
        }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


def host_groups(host_events: Sequence[str], bundle=None) -> Dict[str, str]:
    """Host event -> cross-validation fold: host events at most 10 days apart share most of their placebo (host)
    days, so they are held out together (``evaluation.event_groups``, the rule of H-A)."""
    from urban_resilience.grid.evaluation import registry_event_groups

    return registry_event_groups(sorted(set(host_events)), bundle=bundle)


def learned_cross_validation(
    out_dir: Path, groups: Optional[Dict[str, str]] = None
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Leave-one-host-group-out predictions of ``LearnedMechanismPolicy`` from a run's saved tool features.

    ``groups`` maps each host event to its fold (default ``host_groups``: events at most 10 days apart together), so
    no host day is in both the training and the held-out pseudo-events."""
    from urban_resilience.grid.mechanism_agent import LearnedMechanismPolicy

    out_dir = Path(out_dir)
    truth = pd.read_csv(out_dir / "truth.csv", dtype={"area_id": str})
    feats = pd.read_csv(out_dir / "tool_features.csv.gz", dtype={"area_id": str})
    data = feats.merge(truth[["event_id", "area_id", "truth", "host_event"]], on=["event_id", "area_id"])
    groups = groups or host_groups(data["host_event"].unique())
    data["fold"] = data["host_event"].map(groups)
    if data["fold"].isna().any():
        raise KeyError(f"No fold for host events {sorted(data.loc[data['fold'].isna(), 'host_event'].unique())}")
    columns = [c for c in feats.columns if c not in ("event_id", "area_id")]
    predictions = []
    for held in sorted(data["fold"].unique()):
        train, test = data[data["fold"] != held], data[data["fold"] == held]
        policy = LearnedMechanismPolicy.fit(train[columns], train["truth"])
        predictions.append(test[["event_id", "area_id"]].assign(mechanism=policy.predict(test[columns])))
    diagnoses = pd.concat(predictions, ignore_index=True)
    return diagnoses, score(diagnoses, truth)


def train_learned_policy(calibration_dir: Path):
    """``LearnedMechanismPolicy`` fitted on every scored calibration pseudo-event (for use on test events)."""
    from urban_resilience.grid.mechanism_agent import LearnedMechanismPolicy

    calibration_dir = Path(calibration_dir)
    truth = pd.read_csv(calibration_dir / "truth.csv", dtype={"area_id": str})
    feats = pd.read_csv(calibration_dir / "tool_features.csv.gz", dtype={"area_id": str})
    data = feats.merge(truth[["event_id", "area_id", "truth"]], on=["event_id", "area_id"])
    columns = [c for c in feats.columns if c not in ("event_id", "area_id")]
    return LearnedMechanismPolicy.fit(data[columns], data["truth"])


MAIN_AGENT = "llm_agent_learned_estimate"
SINGLE_SHOT = "llm_single_shot_learned_estimate"  # exploratory baseline (addendum 12)
# E4 (addendum 10): variants of the main agent; "no_text" only runs when text evidence is connected
E4_VARIANTS: Dict[str, Dict[str, Any]] = {
    "llm_agent_no_learned_estimate": {"learned": False},
    "llm_agent_no_conflict_step": {"conflict_step": False},
    "llm_agent_no_text": {"drop_tools": ("event_context",), "needs_text": True},
}


def run_llm_semi_synthetic(
    event_ids: Sequence[str],
    make_client: Callable[[], Any],
    out_dir: Path,
    calibration_dir: Path,
    per_stratum: int = 40,
    workers: int = 8,
    seed: int = 0,
    scale_m: int = 1000,
    leave_host_out: bool = True,
    n_boot: int = 1000,
    variants: Optional[Dict[str, Dict[str, Any]]] = None,
    text=None,
    single_shot: bool = False,
    bundle=None,
) -> Dict[str, Any]:
    """E3 (and E4) with the LLM agent on a stratified sample (host event x truth), against the non-LLM policies.

    ``single_shot`` adds the exploratory baseline of addendum 12 (``SingleShotMechanismPolicy``: the main agent's tools,
    including ``learned_estimate``, all called up front and answered in one reply), scored on the same sample and
    reported under ``exploratory``; it does not enter the pre-registered comparisons.

    The main agent (``MAIN_AGENT``) gets every mechanism tool plus ``learned_estimate``. With ``leave_host_out``
    (calibration) the classifier behind that tool -- and the ``learned_classifier`` comparator -- is trained only on
    the pseudo-events of host events outside the held-out event's group (``host_groups``: events at most 10 days apart
    share host days); for test events it is trained on all calibration pseudo-events.
    ``variants`` adds E4 ablations of the main agent (``E4_VARIANTS``): ``learned`` (bool), ``drop_tools``,
    ``conflict_step``; a variant with ``needs_text`` is skipped when ``text`` is not connected. ``text`` attaches, per
    area, the warnings issued before the real host event's onset (never impact records: pseudo-events' activity changes
    are injected and unrelated to real impacts). Runs are resumable.
    """
    from urban_resilience.grid.mechanism_agent import (
        LEARNED_NOTE,
        FixedMechanismPolicy,
        LearnedMechanismPolicy,
        LLMMechanismPolicy,
        RandomMechanismPolicy,
        SingleShotMechanismPolicy,
        stratified_sample,
        summarise_batch,
    )
    from urban_resilience.data import default_beijing_bundle

    data_bundle = bundle or default_beijing_bundle()
    out_dir, calibration_dir = Path(out_dir), Path(calibration_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    connected = text is not None and text.connected
    agents = {MAIN_AGENT: {}}
    for name, spec in (variants or {}).items():
        if spec.get("needs_text") and not connected:
            continue
        agents[name] = spec
    cal_truth = pd.read_csv(calibration_dir / "truth.csv", dtype={"area_id": str})
    cal_feats = pd.read_csv(calibration_dir / "tool_features.csv.gz", dtype={"area_id": str})
    cal = cal_feats.merge(cal_truth[["event_id", "area_id", "truth", "host_event"]], on=["event_id", "area_id"])
    columns = [c for c in cal_feats.columns if c not in ("event_id", "area_id")]
    specs = {e.event_id: e for e in data_bundle.events.load_events(eligible_only=False)}
    folds = host_groups([*cal["host_event"].unique(), *event_ids], data_bundle) if leave_host_out else {}
    truths, samples = [], []
    for event_id in event_ids:
        hosts = load_hosts(event_id, scale_m, data_bundle)
        text_context = None
        if connected:
            spec = specs[event_id]
            text_context = text.contexts(
                spec.onset,
                spec.shock_end + pd.Timedelta(hours=spec.horizon_hours),
                hosts.panel.cells,
                include_impacts=False,
            )
        cases, truth = semi_synthetic_cases(hosts, _features(event_id, scale_m), seed=seed, text_context=text_context)
        scored = truth[~truth["truth"].isin(NOT_SCORED)]
        sample = stratified_sample(scored, per_stratum=per_stratum, seed=seed, by=("host_event", "truth"))
        truths.append(truth)
        samples.append(sample)
        train = cal[cal["host_event"].map(folds) != folds[event_id]] if leave_host_out else cal
        learned = LearnedMechanismPolicy.fit(train[columns], train["truth"])
        policies: Dict[str, Callable[[], Any]] = {
            "fixed_order": FixedMechanismPolicy,
            "random_order": lambda: RandomMechanismPolicy(seed=0),
            "learned_classifier": lambda learned=learned: learned,
        }
        for name, spec in agents.items():
            tools = {"learned_estimate": learned.as_tool()} if spec.get("learned", True) else None
            policies[name] = lambda tools=tools, spec=spec: LLMMechanismPolicy(
                make_client(),
                extra_tools=tools,
                tool_notes=LEARNED_NOTE if tools else "",
                drop_tools=spec.get("drop_tools", ()),
                conflict_step=spec.get("conflict_step", True),
            )
        if single_shot:
            policies[SINGLE_SHOT] = lambda learned=learned: SingleShotMechanismPolicy(
                make_client(), extra_tools={"learned_estimate": learned.as_tool()}, tool_notes=LEARNED_NOTE
            )
        for name, make in policies.items():
            run_policy_batch(
                list(cases),
                make,
                out_dir / f"{name}.jsonl",
                workers=workers if "llm" in name else 4,
                areas=sample_areas(sample),
                case_source=lambda e, memory, cases=cases: cases[e],
            )
        del cases, hosts
    truth = pd.concat(truths, ignore_index=True)
    sample = pd.concat(samples, ignore_index=True)
    sample.to_csv(out_dir / "sample.csv", index=False)
    scored_truth = truth.merge(sample[["event_id", "area_id"]], on=["event_id", "area_id"])
    report: Dict[str, Any] = {
        "host_events": list(event_ids),
        "per_stratum": per_stratum,
        "cases": int(len(sample)),
        "leave_host_out": leave_host_out,
        "text_connected": connected,
        "agents": {
            k: {kk: (list(vv) if isinstance(vv, tuple) else vv) for kk, vv in v.items()} for k, v in agents.items()
        },
        "policies": {},
        "runs": {},
    }
    diagnoses = {}
    exploratory = [SINGLE_SHOT] if single_shot else []
    for name in ["fixed_order", "random_order", "learned_classifier", *agents, *exploratory]:
        records = pd.DataFrame(list(load_batch_records(out_dir / f"{name}.jsonl").values()))
        records = records.merge(sample[["event_id", "area_id"]], on=["event_id", "area_id"])
        report["runs"][name] = summarise_batch(records)
        diagnoses[name] = scored_records(records)  # a case without an answer counts as a failure (unidentifiable)
        report["policies"][name] = score(diagnoses[name], scored_truth)
    llm = diagnoses[MAIN_AGENT]
    report["primary_llm_vs_learned"] = paired_bootstrap(llm, diagnoses["learned_classifier"], scored_truth, n_boot)
    report["llm_vs_fixed"] = paired_bootstrap(llm, diagnoses["fixed_order"], scored_truth, n_boot)
    agree = llm.merge(diagnoses["learned_classifier"], on=["event_id", "area_id"], suffixes=("", "_learned"))
    report["llm_follows_learned_share"] = float((agree["mechanism"] == agree["mechanism_learned"]).mean())
    report["ablations_vs_main"] = {
        name: paired_bootstrap(diagnoses[name], llm, scored_truth, n_boot) for name in agents if name != MAIN_AGENT
    }
    if single_shot:  # addendum 12: exploratory, outside the pre-registered comparisons
        shot = diagnoses[SINGLE_SHOT]
        report["exploratory"] = {
            "policies": exploratory,
            "single_shot_vs_main": paired_bootstrap(shot, llm, scored_truth, n_boot),
            "single_shot_vs_learned": paired_bootstrap(shot, diagnoses["learned_classifier"], scored_truth, n_boot),
        }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report
