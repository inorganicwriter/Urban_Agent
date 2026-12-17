"""The survival table: every resilience claim of the paper, before and after placebo calibration (paper table 1).

Rows follow the original research questions (memo of 2026-11-20, realigned by addendum 13):

====  ==============================  ==========================================================================
Q1    How much is lost                C1 citywide shock, C2 loss beyond the citywide movement
Q2    How fast and how far it         R1 recovery duration, R2 recovery level, R3 decay constant, R4 citywide
      recovers, and the curve         response curve against the placebo band
Q3    Adaptation and redundancy       C3 rebound gain, neighbour gain
Q4    Does resolution add             S1 identifiable metrics at 1 / 2 / 4 km and district level
      information
Q5    Can it be anticipated (H-A)     C5 placebo-benchmarked delta rho, under both citywide gates
Q6    Why (mechanisms)                C6 semi-synthetic macro F1, C7 external check against impact records
Q7    Does an LLM agent help (H-B)    C8 E3 primary test, C9 hard-case correction (addendum 4)
====  ==============================  ==========================================================================

C4 (a stable unit property) comes from the target diagnostics. ``build_survival_table`` reads whatever outputs exist
(a test-run or rehearsal directory, the measurement summary, the target diagnostics) and marks the rest as pending; it
computes no new statistic. Rows from exploratory analyses are labelled as such.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from scipy.stats import combine_pvalues

from urban_resilience.config import ProjectPaths

GRID = ProjectPaths.OUTPUTS_DIR / "grid"


def _read(path: Optional[Path]) -> Optional[Any]:
    return json.loads(Path(path).read_text(encoding="utf-8")) if path and Path(path).is_file() else None


def _verdict(passed: int, total: int) -> str:
    if total == 0:
        return "pending"
    if passed == 0:
        return "does not survive"
    return "survives" if 2 * passed >= total else f"survives in {passed} of {total} events"


def _row(rid: str, question: str, claim: str, evidence: str, verdict: str, source: str, status: str) -> Dict[str, Any]:
    return {
        "id": rid,
        "question": question,
        "claim": claim,
        "calibrated_evidence": evidence,
        "verdict": verdict,
        "source": source,
        "status": status,  # preregistered | exploratory | descriptive
    }


def _e1_rows(e1: Optional[Dict[str, Any]], panel: str = "1000m") -> List[Dict[str, Any]]:
    rows = []
    items = {k.split("|")[0]: v for k, v in (e1 or {}).items() if k.endswith(f"|{panel}")}
    z = {e: v.get("city_shock_loss_z") for e, v in items.items()}
    sig = sum(1 for v in z.values() if v is not None and np.isfinite(v) and v > 2)
    rows.append(
        _row(
            "C1",
            "Q1 loss",
            "Rain causes a citywide drop in activity",
            "city-level shock-loss z > 2 in "
            + f"{sig} of {len(z)} events ("
            + ", ".join(f"{v:.2f}" if v is not None else "nan" for v in z.values())
            + ")",
            _verdict(sig, len(z)),
            "e1.json",
            "descriptive",
        )
    )

    def share_row(rid, question, claim, metrics):
        passed = {m: 0 for m in metrics}
        for v in items.values():
            for m in metrics:
                s = v["shares"].get(m) or {}
                if s.get("event") is not None and s.get("placebo_p95") is not None:
                    passed[m] += int(s["event"] > s["placebo_p95"])
        best = max(passed.values()) if passed else 0
        detail = "; ".join(f"{m} identifiable in {n} of {len(items)}" for m, n in passed.items())
        return _row(rid, question, claim, detail, _verdict(best, len(items)), "e1.json", "descriptive")

    rows.append(share_row("C2", "Q1 loss", "Units lose beyond the citywide movement", ["rel_shock_loss"]))
    rows.append(
        share_row(
            "C3",
            "Q3 adaptation and redundancy",
            "Inflow shows adaptation (rebound) and redundancy (neighbour absorption)",
            ["rebound_gain", "neighbour_gain"],
        )
    )
    return rows


def _measurement_rows(measure: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
    from urban_resilience.grid.measurement import LEVELS, LOSS, RECOVERY

    if not measure:
        return [
            _row(r, q, c, "not computed yet", "pending", "measurement/summary.json", "exploratory")
            for r, q, c in (
                ("R1", "Q2 recovery", "Recovery duration is identifiable"),
                ("R2", "Q2 recovery", "Recovery level is identifiable"),
                ("R3", "Q2 recovery", "The decay constant is identifiable"),
                ("R4", "Q2 recovery", "The citywide response curve leaves the placebo band"),
                ("S1", "Q4 resolution", "Finer resolution identifies more"),
            )
        ]
    native = {e: v.get("1x", {}) for e, v in measure.items()}
    rows = []
    for rid, metric, claim in (
        ("R1", "recovery_hours", "Recovery duration is identifiable"),
        ("R2", "recovery_level", "Recovery level is identifiable"),
        ("R3", "tau", "The decay constant is identifiable"),
    ):
        flags = [v["recovery"][metric]["identifiable"] for v in native.values() if "recovery" in v]
        parts = [
            f"{e[7:15]}: {100 * v['recovery'][metric]['event']:.1f}% vs {100 * v['recovery'][metric]['placebo_p95']:.1f}%"
            for e, v in native.items()
            if "recovery" in v
        ]
        rows.append(
            _row(
                rid,
                "Q2 recovery",
                claim,
                "; ".join(parts),
                _verdict(sum(flags), len(flags)),
                "measurement/<event>/1x.json",
                "exploratory",
            )
        )
    curves = {e: v["curve"] for e, v in native.items() if "curve" in v}
    combined = {
        k: float(combine_pvalues([c[f"p_{k}"] for c in curves.values()], method="fisher").pvalue) if curves else np.nan
        for k in ("hours", "area")
    }
    # both statistics must pass: neither was fixed in advance, so a disagreement is reported as inconclusive
    curve_verdict = "pending" if not curves else "survives" if max(combined.values()) <= 0.05 else "inconclusive"
    rows.append(
        _row(
            "R4",
            "Q2 recovery",
            "The citywide response curve leaves the placebo band more than ordinary days do",
            "; ".join(
                f"{e[7:15]}: {c['hours_above_band']} h above (placebo max {max(c['placebo_hours'])}, "
                f"p = {c['p_hours']:.2f}; area p = {c['p_area']:.2f})"
                for e, c in curves.items()
            )
            + f"; Fisher p = {combined['hours']:.3f} (hours), {combined['area']:.3f} (area)",
            curve_verdict,
            "measurement/<event>/1x.json",
            "exploratory",
        )
    )
    counts = []
    for level in LEVELS:
        n = 0
        for v in measure.values():
            item = v.get(level, {})
            n += sum(bool(item.get("loss", {}).get(m, {}).get("identifiable")) for m in LOSS)
            n += sum(bool(item.get("recovery", {}).get(m, {}).get("identifiable")) for m in RECOVERY)
        counts.append((level, n))
    finest, coarsest = counts[0][1], max(n for _, n in counts[1:]) if len(counts) > 1 else 0
    rows.append(
        _row(
            "S1",
            "Q4 resolution",
            "Finer resolution identifies more (event x metric pairs identifiable per level)",
            ", ".join(f"{lvl}: {n}" for lvl, n in counts) + " (counts only, no interval or multiplicity control)",
            "no evidence of a gain" if finest <= coarsest else "more pairs, uncertainty not assessed",
            "measurement/summary.json",
            "exploratory",
        )
    )
    return rows


def _stability_row(diagnostics: Optional[Dict[str, Any]], panel: str = "1000m") -> Dict[str, Any]:
    pairs = (diagnostics or {}).get(panel, {}).get("pairs", [])
    if not pairs:
        return _row(
            "C4",
            "Q1 loss",
            "Resilience is a stable unit property",
            "not computed",
            "pending",
            "targets/diagnostics.json",
            "descriptive",
        )
    near = [p["cumulative_loss_placebo_adjusted"] for p in pairs if p.get("days_apart", 99) <= 10]
    far = [p["cumulative_loss_placebo_adjusted"] for p in pairs if p.get("days_apart", 0) > 10]
    detail = (
        f"placebo-adjusted rank correlation of cumulative loss: events <= 10 days apart "
        f"{min(near, default=np.nan):.2f}..{max(near, default=np.nan):.2f}; further apart "
        f"{min(far, default=np.nan):.2f}..{max(far, default=np.nan):.2f}"
    )
    stable = bool(far) and float(np.median(far)) >= 0.3
    return _row(
        "C4",
        "Q1 loss",
        "Resilience is a stable unit property",
        detail,
        "survives" if stable else "does not survive",
        "targets/diagnostics.json",
        "descriptive",
    )


def _external_summary(external: Optional[Dict[str, Any]]) -> tuple[str, str]:
    """Summarises ``external_check.json`` into (calibrated_evidence, verdict) for C7."""
    if not external:
        return "not run", "pending"
    status = external.get("status")
    if status:
        return str(status), "pending"
    events = {e: v for e, v in (external.get("events") or {}).items() if v.get("areas_with_record", 0) > 0}
    if not events:
        return "no event has impact records in its window", "pending"
    seen = set(external.get("saw_impact_records") or ())
    preferred = ("fixed_order", "learned_classifier", "llm_no_impacts", "llm_with_memory", "llm_without_memory")
    names = list(dict.fromkeys([p for p in preferred if any(p in ev.get("policies", {}) for ev in events.values())]))
    for ev in events.values():
        for p in ev.get("policies", {}):
            if p not in names and "@" not in p:
                names.append(p)
    parts = []
    blind_sig = 0
    for name in names:
        tested, sig, ratios = 0, 0, []
        saw = name in seen
        for ev in events.values():
            stats = (ev.get("policies") or {}).get(name)
            if not stats:
                continue
            saw = saw or bool(stats.get("saw_impact_records"))
            p_val, rr = stats.get("fisher_p"), stats.get("rate_ratio")
            if p_val is not None:
                tested += 1
                if p_val < 0.05 and (rr is None or rr > 1.0):
                    sig += 1
            if rr is not None and np.isfinite(rr):
                ratios.append(float(rr))
        if not tested:
            continue
        if not saw:
            blind_sig = max(blind_sig, sig)
        rr_text = f" (RR {min(ratios):.2f}..{max(ratios):.2f})" if ratios else ""
        tag = " [saw impacts]" if saw else ""
        parts.append(f"{name}{tag}: {sig}/{tested} events p<0.05{rr_text}")
    if not parts:
        return "see external_check.json", "descriptive"
    verdict = "descriptive" if blind_sig == 0 else f"partial ({blind_sig}/{len(events)} events, blind)"
    return "; ".join(parts), verdict


def _test_rows(
    results: Optional[Dict[str, Any]],
    e3: Optional[Dict[str, Any]],
    external: Optional[Dict[str, Any]],
    hard: Optional[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    results = results or {}
    rows = []
    ha = results.get("h_a", {}).get("primary_by_gate", {})
    rows.append(
        _row(
            "C5",
            "Q5 anticipation (H-A)",
            "Pre-event mobility rhythm anticipates loss beyond its own ordinary-day power",
            "; ".join(
                f"{g} gate: {v.get('decision')} (Fisher p = {v['fisher_p']:.3f})"
                if "fisher_p" in v
                else f"{g} gate: {v.get('decision')} ({v.get('reason', '')})"
                for g, v in ha.items()
            )
            or "not run",
            (ha.get("current") or {}).get("decision", "pending"),
            "results.json h_a",
            "preregistered",
        )
    )
    policies = (e3 or {}).get("policies", {})
    rows.append(
        _row(
            "C6",
            "Q6 why (mechanisms)",
            "The dominant mechanism can be identified (semi-synthetic, known truth)",
            ", ".join(f"{k}: macro F1 {v['macro_f1']:.3f}" for k, v in policies.items() if "macro_f1" in v)
            or "not run",
            "descriptive" if policies else "pending",
            "e3/report.json",
            "descriptive",
        )
    )
    ext_evidence, ext_verdict = _external_summary(external)
    rows.append(
        _row(
            "C7",
            "Q6 why (mechanisms)",
            "Higher semi-synthetic accuracy carries over to real events (impact records)",
            ext_evidence,
            ext_verdict,
            "external_check.json",
            "descriptive",
        )
    )
    p = results.get("e3_primary") or {}
    decision = (
        "pending"
        if not p
        else "supported"
        if p.get("ci_low", 0) > 0
        else "not supported"
        if p.get("ci_high", 0) < 0
        else "inconclusive"
    )
    rows.append(
        _row(
            "C8",
            "Q7 LLM agent (H-B)",
            "The LLM agent beats the best non-LLM policy at mechanism diagnosis (E3)",
            f"delta macro F1 {p['delta_macro_f1']:+.3f} [{p['ci_low']:+.3f}, {p['ci_high']:+.3f}]" if p else "not run",
            decision,
            "results.json e3_primary",
            "preregistered",
        )
    )
    h = (hard or {}).get("primary") or (results.get("h_b_hard_cases") or {}).get("primary") or {}
    rows.append(
        _row(
            "C9",
            "Q7 LLM agent (H-B)",
            "The LLM agent corrects hard-case predictions better than the best non-LLM controller",
            (
                f"MAE gain difference vs {h.get('best_non_llm')}: {h['mean_gain_difference']:+.4f} "
                f"[{h['ci95'][0]:+.4f}, {h['ci95'][1]:+.4f}] on {h['cases_both_kept']} cases"
                if "ci95" in h
                else h.get("reason", "not run")
            ),
            h.get("decision", "pending"),
            "hard_cases/report.json",
            "preregistered (secondary, addendum 9)",
        )
    )
    return rows


def _mark_unfinished(rows: List[Dict[str, Any]], manifest: Optional[Dict[str, Any]]) -> None:
    """Test-run rows of a run that is not closed are provisional: an interrupted run, or one held open by LLM cases
    without an answer, has written its reports already (``test_run.run_test``). Cases closed with ``--accept-errors``
    are named in the LLM rows' evidence, since they were scored as LLM failures."""
    status = (manifest or {}).get("status", "no manifest")
    errors = sum(((manifest or {}).get("unresolved_errors") or {}).values())
    for row in rows:
        if status != "finished" and row["verdict"] != "pending":
            row["verdict"] = f"provisional ({status}): {row['verdict']}"
        if errors and row["id"] in ("C8", "C9"):
            row["calibrated_evidence"] += f"; {errors} LLM cases without an answer scored as failures"


def build_survival_table(
    run_dir: Optional[Path] = None,
    measurement: Optional[Path] = None,
    diagnostics: Optional[Path] = GRID / "targets" / "diagnostics.json",
) -> List[Dict[str, Any]]:
    """All rows, ordered by question; missing inputs give pending rows, and the test-run rows of a run whose
    ``manifest.json`` is not ``finished`` are marked provisional."""
    run_dir = Path(run_dir) if run_dir else None
    rows = _e1_rows(_read(run_dir / "e1.json") if run_dir else None)
    rows.insert(2, _stability_row(_read(diagnostics)))
    rows += _measurement_rows(_read(Path(measurement) / "summary.json") if measurement else None)
    test_rows = _test_rows(
        _read(run_dir / "results.json") if run_dir else None,
        _read(run_dir / "e3" / "report.json") if run_dir else None,
        _read(run_dir / "external_check.json") if run_dir else None,
        _read(run_dir / "hard_cases" / "report.json") if run_dir else None,
    )
    if run_dir is not None:
        _mark_unfinished(test_rows, _read(run_dir / "manifest.json"))
    rows += test_rows
    order = ["Q1", "Q2", "Q3", "Q4", "Q5", "Q6", "Q7"]
    return sorted(rows, key=lambda r: (order.index(r["question"][:2]), r["id"]))


def to_markdown(rows: List[Dict[str, Any]]) -> str:
    """The table as Markdown (paper table 1 draft)."""
    head = "| ID | Question | Claim | Placebo-calibrated evidence | Verdict | Status | Source |\n|---|---|---|---|---|---|---|"
    lines = [
        f"| {r['id']} | {r['question']} | {r['claim']} | {r['calibrated_evidence']} | {r['verdict']} | {r['status']} "
        f"| `{r['source']}` |"
        for r in rows
    ]
    return "\n".join([head, *lines]) + "\n"
