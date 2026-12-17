"""The one-shot pre-registered test run (pre-registration section 8, addenda 8-10) and its rehearsal.

``run_test`` evaluates the test events once and writes everything under ``outputs/grid/test_run/``:

* ``h_a/`` -- hypothesis A (``evaluation.evaluate`` in test mode, plus the placebo-benchmarked primary test under the
  current and the pre-registered citywide gate);
* ``e1.json`` -- identifiability shares and the city-level shock loss per event (descriptive);
* ``e3/`` -- the semi-synthetic mechanism test with the LLM agent, the E4 ablations and (exploratory, addendum 12) the
  single-shot LLM baseline;
* ``hard_cases/`` -- H-B on hard cases (addendum 4, restored by addendum 13): fixed, random, learned router and LLM
  controllers on the 200 flagged units per event, and the paired comparison of the LLM with the best non-LLM one;
* ``real/`` -- diagnoses on the real test events: fixed rules and classifier on every area, the LLM agent with and
  without memory on a fixed sample of areas, and their agreement (descriptive); (exploratory) the LLM agent without
  impact records on areas sampled by record status;
* ``external_check.json`` -- areas with and without impact records (when the impact ledger is connected);
* ``manifest.json`` -- code commit, input hashes, environment, LLM settings and served model versions, and the
  SHA-256 of every output file.

LLM runs keep a trace per case (cited evidence, failed checks, rejection type, tool outputs) and the full exchange in
``<run>.transcripts.jsonl`` (with any subagent sessions). No case drops out of a comparison (addendum of 2026-12-15):
a reply without a usable JSON object is rejected (``unparseable_reply``) like any invalid answer, and a case still
without an answer after the client's retries (a transport or provider error) counts as a failure of its policy
(``unresolved_error``). A test run with such cases is not closed: running it again retries them; ``--accept-errors``
closes it with the cases counted as failures (``manifest.json``: ``unresolved_errors``).

Prerequisites (data integration, not part of the run): the panels, event registry, targets and features have been
rebuilt with the test-period data (``prepare_beijing_data.py build-grid-panel``, ``build-grid-expanded``,
``build-grid-targets``, ``build-grid-features``). The test run refuses to start on a working tree with uncommitted
changes, refuses to run again once finished (an interrupted run resumes: every step is resumable, but only with the
commit, input hashes, settings and package versions it started with; ``resume_mismatches``), and asks for explicit
confirmation after printing its LLM case estimate. ``rehearsal=True`` runs the same steps on the
calibration events into ``outputs/grid/rehearsal/<time>/`` with small samples; ``ScriptedRuleClient`` stands in for
the LLM there, offline.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Callable, Dict, List, Optional, Sequence
import zlib

import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths
from urban_resilience.data.local_beijing import BEIJING_CALIBRATION_EVENTS
from urban_resilience.fileio import write_text_atomic

CALIBRATION_EVENTS = BEIJING_CALIBRATION_EVENTS  # one list, defined with the data bundle
GRID = ProjectPaths.OUTPUTS_DIR / "grid"
TEST_ROOT = GRID / "test_run"
REHEARSAL_ROOT = GRID / "rehearsal"
CALIBRATION_SYNTHETIC = GRID / "evaluation" / "calibration" / "synthetic"
PER_STRATUM = 40  # addendum 8
MEMORY_AREAS = 150  # areas sampled once (seed 0) for the with/without-memory comparison on real events
TOKENS_PER_CASE = 7400  # calibration average, for the cost estimate only
TOKENS_PER_SINGLE_SHOT = 3500  # rough guess (one reply over every tool output), for the cost estimate only
BEYOND_CITY = ("local_exposure_loss", "functional_sensitivity_loss")
EXTERNAL_ARM = "llm_no_impacts"  # addendum 12: the main agent without impact records, for the external check
EXTERNAL_PER_GROUP = 100  # areas with and without impact records per event in that arm (seed 0)
PACKAGES = ("numpy", "pandas", "scipy", "scikit-learn", "lightgbm", "geopandas", "shapely", "pyproj")
HARD_CASE_BUDGET = 200  # addendum 4: flagged units per event
HARD_CASE_TARGET = "excess_cumulative_loss"  # addendum 4


# ---------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------


def test_event_ids(bundle=None) -> List[str]:
    """Eligible events of the registry that are not calibration events."""
    from urban_resilience.data import default_beijing_bundle

    data_bundle = bundle or default_beijing_bundle()
    return data_bundle.test_event_ids()


def sha256_file(path: Path) -> str:
    """SHA-256 of a file, read in blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_state(root: Path = ProjectPaths.ROOT_DIR) -> Dict[str, Any]:
    """Current commit and whether tracked files have uncommitted changes."""

    def run(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=False).stdout.strip()

    return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def estimate_llm_cases(
    n_events: int,
    per_stratum: int,
    n_variants: int,
    memory_areas: int,
    single_shot: bool = False,
    external_cases: int = 0,
    hard_cases: int = 0,
) -> Dict[str, int]:
    """Number of LLM cases and approximate tokens of a test run, for the confirmation step.

    ``single_shot`` and ``external_cases`` (an upper bound) count the exploratory arms of addendum 12; ``hard_cases``
    the H-B hard cases (addendum 4, at most the budget per event).
    """
    e3 = n_events * 6 * per_stratum * (1 + n_variants)
    real = memory_areas * n_events * 2
    shot = n_events * 6 * per_stratum if single_shot else 0
    return {
        "e3_e4_cases": e3,
        "real_event_cases": real,
        "hard_cases": hard_cases,
        "single_shot_cases": shot,
        "external_arm_cases": external_cases,
        "total_cases": e3 + real + hard_cases + shot + external_cases,
        "approx_tokens": (e3 + real + hard_cases + external_cases) * TOKENS_PER_CASE + shot * TOKENS_PER_SINGLE_SHOT,
    }


def input_hashes(event_ids: Sequence[str], panel: str = "1000m") -> Dict[str, str]:
    """SHA-256 of every input a run reads: the panel, targets and features of the calibration and given events, static
    features, rainfall, event registry and calendar (paths relative to the project root; missing files are skipped)."""
    from urban_resilience.grid.targets import EVENT_REGISTRY, HOLIDAYS, TARGETS_DIR

    sources = ProjectPaths.DATA_DIR / "beijing_sources"
    files: List[Path] = [
        EVENT_REGISTRY,
        HOLIDAYS,
        *sorted(sources.glob("gridded_hourly_precip*.npz")),  # every rainfall product (one per period)
        GRID / "features" / f"static_{panel}.csv",
    ]
    files += sorted(p for p in (GRID / f"inflow_{panel}").rglob("*") if p.is_file())
    for event_id in dict.fromkeys([*CALIBRATION_EVENTS, *event_ids]):
        files += [TARGETS_DIR / event_id / panel / name for name in ("units.csv", "summary.json")]
        files.append(GRID / "features" / event_id / panel / "features.csv")
    root = ProjectPaths.ROOT_DIR
    out = {}
    for path in files:
        if Path(path).is_file():
            try:
                key = Path(path).resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                key = Path(path).as_posix()
            out[key] = sha256_file(path)
    return out


def environment() -> Dict[str, Any]:
    """Python, platform and the versions of the packages the results depend on."""
    from importlib import metadata

    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": sys.version.split()[0], "platform": platform.platform(), "packages": versions}


def resume_mismatches(manifest: Dict[str, Any], run_state: Dict[str, Any], git: Dict[str, Any]) -> List[str]:
    """What differs between the run recorded in ``manifest`` and the run about to resume it: the code commit, every
    setting and input hash in ``run_state``, and the Python and package versions (empty list = safe to resume)."""

    def normal(value: Any) -> Any:
        return json.loads(json.dumps(value, default=str))

    changed = []
    if (manifest.get("git") or {}).get("commit") != git.get("commit"):
        changed.append(f"code commit ({(manifest.get('git') or {}).get('commit')} -> {git.get('commit')})")
    for key, value in run_state.items():
        if key in manifest and normal(manifest[key]) != normal(value):
            if isinstance(value, dict) and isinstance(manifest[key], dict):
                old = manifest[key]
                keys = sorted(k for k in set(value) | set(old) if normal(value.get(k)) != normal(old.get(k)))
                changed.append(f"{key} ({', '.join(keys[:5])}{', ...' if len(keys) > 5 else ''})")
            else:
                changed.append(key)
    recorded = manifest.get("environment") or {}
    current = environment()
    for key in ("python", "packages"):
        if key in recorded and normal(recorded[key]) != normal(current[key]):
            changed.append(f"environment {key}")
    return changed


def llm_settings(model_label: str) -> Dict[str, Any]:
    """The LLM settings of a run, without credentials: provider host, model names, sampling and the call budget."""
    import os
    from urllib.parse import urlparse

    from urban_resilience.grid.mechanism_agent import MAX_CALLS
    from urban_resilience.llm.client import DEFAULT_MAX_ATTEMPTS, DEFAULT_TIMEOUT_S

    base = os.environ.get("URBAN_LLM_BASE_URL", "")
    return {
        "model_label": model_label,
        "model_env": os.environ.get("URBAN_LLM_MODEL"),
        "base_url_host": urlparse(base).netloc or None,
        "temperature": 0.0,
        "max_tokens": 2048,
        "max_tool_calls": MAX_CALLS,
        "request_timeout_s": DEFAULT_TIMEOUT_S,
        "request_attempts": DEFAULT_MAX_ATTEMPTS,
    }


def unresolved_errors(out: Path) -> Dict[str, int]:
    """Cases per run file (relative path) whose latest record still has an ``error``: a transport or provider failure
    that the client's retries did not resolve. Replies the model got wrong are not errors (they are rejections)."""
    from urban_resilience.adapters.jsonl_store import iter_jsonl

    counts: Dict[str, int] = {}
    for path in sorted(Path(out).rglob("*.jsonl")):
        if path.name.endswith(".transcripts.jsonl"):
            continue
        latest: Dict[tuple, Dict[str, Any]] = {}
        for rec in iter_jsonl(path):
            latest[(rec.get("event_id"), rec.get("area_id", rec.get("unit_id")))] = rec
        failed = sum(1 for rec in latest.values() if rec.get("error") is not None)
        if failed:
            counts[path.relative_to(out).as_posix()] = failed
    return counts


def served_models(out: Path) -> Dict[str, int]:
    """Replies per model version the provider reported serving, summed over every run file under ``out``."""
    from urban_resilience.adapters.jsonl_store import iter_jsonl

    totals: Dict[str, int] = {}
    for path in Path(out).rglob("*.jsonl"):
        if path.name.endswith(".transcripts.jsonl"):
            continue
        for record in iter_jsonl(path):  # a line torn by an interrupted write is skipped, not fatal
            for k, v in (record.get("served_models") or {}).items():
                totals[k] = totals.get(k, 0) + int(v)
    return totals


class ScriptedRuleClient:
    """Offline stand-in for the LLM (rehearsals, tests): calls the rule tree's tools in order, then answers with the
    rule tree's conclusion, citing one recorded value. It exercises the agent loop without any network call.

    It serves both agents: the mechanism agent (``rule_diagnosis``) and the H-B hard-case controller
    (``agentic.rule_decision`` over the tools in ``agentic.FIXED_ORDER``)."""

    ORDER = ("data_quality", "loss_profile", "redistribution", "postponement", "rain_exposure", "land_use")

    def __init__(self):
        self.token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def complete_json(self, messages: List[Dict[str, str]], **_: Any) -> Dict[str, Any]:
        tokens = sum(len(m.get("content", "")) for m in messages) // 4
        self.token_usage["prompt_tokens"] += tokens
        self.token_usage["total_tokens"] += tokens + 20
        self.token_usage["completion_tokens"] += 20

        def restore(output: Dict[str, Any]) -> Dict[str, Any]:
            return {k: (float("nan") if v is None else v) for k, v in output.items()}

        if messages and messages[0].get("content", "").startswith("You resolve hard cases"):
            return self._hard_case(messages)
        first = json.loads(messages[1]["content"]) if len(messages) > 1 else {}
        if "tool_outputs" in first:  # single-shot baseline: every output arrives at once
            return self._final([(o["call_id"], restore(o["output"])) for o in first["tool_outputs"]])
        outputs = []
        for m in messages[2:]:
            if m["role"] == "user":
                payload = json.loads(m["content"])
                outputs.append((payload["call_id"], restore(payload["output"])))
        called = [cid.split("_", 2)[2] for cid, _ in outputs]
        for tool in self.ORDER:
            if tool not in called:
                return {"action": "call_tool", "tool": tool}
        return self._final(outputs)

    @staticmethod
    def _hard_case(messages: List[Dict[str, str]]) -> Dict[str, Any]:
        """H-B protocol: the fixed tool order, then the deterministic resolution rule on the recorded outputs."""
        from urban_resilience.grid.agentic import FIXED_ORDER, ToolLedger, UnitCase, rule_decision

        head = json.loads(messages[1]["content"])
        outputs = [json.loads(m["content"]) for m in messages[2:] if m["role"] == "user"]
        called = [o["call_id"].split("_", 2)[2] for o in outputs]
        for tool in FIXED_ORDER:
            if tool not in called:
                return {"action": "call_tool", "tool": tool}
        by_tool = {o["call_id"].split("_", 2)[2]: o["output"] for o in outputs}

        def num(value: Any) -> float:  # tool outputs reach the model with NaN as null
            return float("nan") if value is None else float(value)

        case = UnitCase(
            unit_id=str(head["unit_id"]),
            base_pred=num(head["base_prediction"]),
            pred_a=num(by_tool["model_disagreement"]["without_mobility"]),
            neighbour_pred=num(by_tool["neighbourhood"]["neighbour_mean_prediction"]),
            pred_sd=num(head["sd"]),
            features={},
        )
        ledger = ToolLedger(case)
        for o in outputs:
            restored = {k: (float("nan") if v is None else v) for k, v in o["output"].items()}
            ledger.calls[o["call_id"]] = {"tool": o["call_id"].split("_", 2)[2], "output": restored}
        decision = rule_decision(case, ledger)
        cid = outputs[0]["call_id"]
        key = next(iter(outputs[0]["output"]))
        return {
            "action": "final",
            "decision": decision.action,
            "value": decision.value,
            "evidence": [{"call_id": cid, "key": key, "value": outputs[0]["output"][key]}],
            "rationale": decision.rationale,
        }

    @staticmethod
    def _final(outputs: List[tuple]) -> Dict[str, Any]:
        """The rule tree's conclusion on the given tool outputs, citing one recorded value."""
        from urban_resilience.grid.mechanism_agent import AreaCase, EvidenceLedger, rule_diagnosis

        ledger = EvidenceLedger(AreaCase("scripted", "scripted", {}))
        for cid, out in outputs:
            ledger.calls[cid] = {"tool": cid.split("_", 2)[2], "output": out}
        diagnosis = rule_diagnosis(ledger.case, ledger)
        cid, out = outputs[0]
        key = next(iter(out))
        value = out[key]
        value = None if isinstance(value, float) and np.isnan(value) else value
        return {
            "action": "final",
            "mechanism": diagnosis.mechanism,
            "confidence": diagnosis.confidence,
            "evidence": [{"call_id": cid, "key": key, "value": value}],
            "rationale": diagnosis.rationale,
        }


# ---------------------------------------------------------------------------------------------------------------
# steps
# ---------------------------------------------------------------------------------------------------------------


def e1_summary(event_ids: Sequence[str], panels: Sequence[str] = ("1000m",)) -> Dict[str, Any]:
    """Identifiability shares (event vs placebo 95th percentile) and city-level shock loss (addendum 7)."""
    from urban_resilience.grid.mechanism_agent import IDENTIFIABILITY_METRICS, event_identifiability
    from urban_resilience.grid.targets import TARGETS_DIR

    out: Dict[str, Any] = {}
    for event_id in event_ids:
        for panel in panels:
            path = TARGETS_DIR / event_id / panel / "summary.json"
            if not path.is_file():
                continue
            placebo = json.loads(path.read_text(encoding="utf-8")).get("placebo") or {}
            shares = {
                m: {
                    "event": placebo.get(f"{m}_share_z2_event"),
                    "placebo_p95": (
                        float(np.nanpercentile(placebo[f"{m}_share_z2_placebo"], 95))
                        if placebo.get(f"{m}_share_z2_placebo")
                        else None
                    ),
                }
                for m in IDENTIFIABILITY_METRICS
            }
            out[f"{event_id}|{panel}"] = {
                "placebos": len(placebo.get("placebo_onsets", [])),
                "shares": shares,
                "identifiable": event_identifiability({"placebo": placebo}),
                "city_shock_loss": placebo.get("city_shock_loss"),
                "city_shock_loss_z": placebo.get("city_shock_loss_z"),
            }
    return out


def hypothesis_a(
    event_ids: Sequence[str], out_dir: Path, rehearsal: bool, n_boot: int, panel: str = "1000m", bundle=None
) -> Dict[str, Any]:
    """H-A in test mode (train on calibration, evaluate on test events) and the placebo-benchmarked primary test.

    The primary test is reported under both citywide gates (addendum 11.5): the current one (``shock_loss``, D5) and
    the one pre-registered in section 3 (``cumulative_loss``). Without any event passing a gate, its decision is
    inconclusive (section 6).
    """
    from urban_resilience.grid.evaluation import (
        EvaluationConfig,
        _feature_context,
        calibration_config,
        citywide_shock_gate,
        combined_placebo_test,
        evaluate,
        placebo_benchmark,
    )

    out_dir = Path(out_dir)
    if rehearsal:
        config = calibration_config(panel=panel, n_boot=n_boot, event_ids=event_ids, bundle=bundle)
    else:
        groups = {e: e for e in [*CALIBRATION_EVENTS, *event_ids]}
        config = EvaluationConfig("test", panel, CALIBRATION_EVENTS, list(event_ids), groups, n_boot, bundle=bundle)
    candidates = list(config.eval_events)
    result = evaluate(config, out_dir)
    ctx = _feature_context(panel, bundle)
    gates = {
        "current": {e: citywide_shock_gate(e, panel) for e in candidates},
        "preregistered": {e: citywide_shock_gate(e, panel, metric="cumulative_loss") for e in candidates},
    }
    benchmarks: Dict[str, Dict[str, Any]] = {}
    primary: Dict[str, Any] = {}
    for gate, flags in gates.items():
        passing = [e for e in candidates if flags[e].get("passed")]
        if rehearsal:
            passing = passing[:1]
        if not passing:
            primary[gate] = {"decision": "inconclusive", "reason": "no event passes this gate (section 6)", "events": 0}
            continue
        for e in passing:
            if e not in benchmarks:
                benchmarks[e] = placebo_benchmark(e, panel, "cumulative_loss", "lightgbm", ctx, bundle=bundle)
        primary[gate] = {**combined_placebo_test([benchmarks[e] for e in passing]), "event_ids": passing}
    (out_dir / "placebo_benchmark.json").write_text(
        json.dumps(
            {
                "benchmarks": list(benchmarks.values()),
                "combined": primary["current"],
                "by_gate": primary,
                "gates": gates,
            },
            indent=2,
            default=float,
        ),
        encoding="utf-8",
    )
    return {
        "primary": primary["current"],
        "primary_by_gate": primary,
        "gates": gates,
        "tests": {
            k: {kk: v[kk] for kk in ("mean_delta_rho", "ci95", "p_holm", "decision")}
            for k, v in result["tests"].items()
        },
    }


def hard_case_test(
    event_ids: Sequence[str],
    out_dir: Path,
    make_client: Callable[[], Any],
    rehearsal: bool,
    budget: int = HARD_CASE_BUDGET,
    n_boot: int = 1000,
    workers: int = 8,
    panel: str = "1000m",
    bundle=None,
) -> Dict[str, Any]:
    """H-B on hard cases (addendum 4; restored before the LLM run by addendum 13).

    Per event, triage flags up to ``budget`` units (``agentic.build_cases``: out-of-fold LightGBM A+M prediction of
    ``excess_cumulative_loss``); the cases are stored once in ``cases.json`` so that a resumed run decides on the same
    inputs. Controllers: fixed order, random order (seed 0, per event), the learned router trained on the hard cases
    of the calibration events (rehearsal: on the other event group) and the LLM agent (resumable, traced). The primary
    statistic is ``agentic.compare_controllers``; per-event scores are descriptive.
    """
    from urban_resilience.grid.agentic import (
        Decision,
        FixedPolicy,
        LearnedRouter,
        LLMAgentPolicy,
        RandomPolicy,
        build_cases,
        case_from_dict,
        case_to_dict,
        compare_controllers,
        llm_decision_rows,
        run_hard_case_batch,
        score_policy,
    )
    from urban_resilience.grid.evaluation import calibration_config, load_event_data

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    def cases_of(events: Sequence[str], path: Path, n: int) -> Dict[str, Dict[str, Any]]:
        stored = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
        for e in events:
            if e not in stored:
                data = load_event_data(e, panel, bundle=bundle)
                cases, _ = build_cases(data, HARD_CASE_TARGET, n)
                observed = data.frame[HARD_CASE_TARGET].astype(float)
                stored[e] = {
                    "cases": [case_to_dict(c) for c in cases],
                    "observed": {c.unit_id: float(observed[c.unit_id]) for c in cases},
                }
                write_text_atomic(path, json.dumps(stored, indent=1, default=float))
        return {e: stored[e] for e in events}

    test = cases_of(event_ids, out_dir / "cases.json", budget)
    cases = {e: [case_from_dict(c) for c in item["cases"]] for e, item in test.items()}
    observed = {e: item["observed"] for e, item in test.items()}
    if rehearsal:
        groups = calibration_config(panel, event_ids=event_ids, bundle=bundle).event_groups
        training = {e: (cases[e], observed[e]) for e in event_ids}
    else:
        groups = None
        calib = cases_of(CALIBRATION_EVENTS, out_dir / "training_cases.json", HARD_CASE_BUDGET)
        training = {e: ([case_from_dict(c) for c in v["cases"]], v["observed"]) for e, v in calib.items()}

    def router_for(event_id: str) -> LearnedRouter:
        use = [e for e in training if groups is None or groups[e] != groups[event_id]]
        return LearnedRouter().fit(
            [c for e in use for c in training[e][0]], [training[e][1][c.unit_id] for e in use for c in training[e][0]]
        )

    rows: List[Dict[str, Any]] = []
    for e in event_ids:
        for policy in (FixedPolicy(), RandomPolicy(seed=0), router_for(e)):
            for c in cases[e]:
                d = policy.decide(c)
                rows.append(
                    {"event_id": e, "unit_id": c.unit_id, "policy": policy.name, "action": d.action, "value": d.value}
                )
    llm = run_hard_case_batch(
        cases, lambda: LLMAgentPolicy(make_client()), out_dir / "llm_agent.jsonl", workers=workers
    )
    errors = int(llm["error"].notna().sum()) if len(llm) else 0
    rows += llm_decision_rows(llm, cases)  # a case without an answer: the base prediction kept, as when rejected
    frame = pd.DataFrame(rows)
    base = {(e, c.unit_id): c.base_pred for e in event_ids for c in cases[e]}
    frame["base_pred"] = [base[(e, u)] for e, u in zip(frame["event_id"], frame["unit_id"])]
    frame["observed"] = [observed[e][u] for e, u in zip(frame["event_id"], frame["unit_id"])]
    frame.to_csv(out_dir / "decisions.csv", index=False)
    per_event: Dict[str, Any] = {}
    for e in event_ids:
        flags: Dict[str, int] = {}
        for c in cases[e]:
            for f in c.flags:
                flags[f] = flags.get(f, 0) + 1
        per_event[e] = {"cases": len(cases[e]), "flags": flags}
        for name, group in frame[frame["event_id"] == e].groupby("policy"):
            order = {c.unit_id: c for c in cases[e]}
            sub = [order[u] for u in group["unit_id"]]
            decisions = [Decision(a, float(v), []) for a, v in zip(group["action"], group["value"])]
            per_event[e][name] = score_policy(sub, decisions, observed[e])
    rejections = llm["rejection"].value_counts().to_dict() if len(llm) and "rejection" in llm else {}
    if errors:
        rejections["unresolved_error"] = rejections.get("unresolved_error", 0) + errors
    report = {
        "target": HARD_CASE_TARGET,
        "budget": budget,
        "primary": compare_controllers(frame, n_boot=n_boot),
        "llm_errors_unresolved": errors,
        "llm_rejections_by_type": {str(k): int(v) for k, v in rejections.items()},
        "per_event": per_event,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    return report


def real_event_diagnoses(
    event_ids: Sequence[str],
    out_dir: Path,
    make_client: Callable[[], Any],
    learned,
    text=None,
    memory_areas: int = MEMORY_AREAS,
    seed: int = 0,
    panel: str = "1000m",
    workers: int = 8,
    bundle=None,
) -> Dict[str, Any]:
    """Fixed rules and classifier on every area; the LLM agent with and without memory on a fixed area sample."""
    from urban_resilience.grid.mechanism_agent import (
        LEARNED_NOTE,
        FixedMechanismPolicy,
        LLMMechanismPolicy,
        build_area_cases,
        load_batch_records,
        run_policy_batch,
        scored_records,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = lambda e, memory: build_area_cases(e, panel, memory, text=text, bundle=bundle)  # noqa: E731
    run_policy_batch(event_ids, FixedMechanismPolicy, out_dir / "fixed_order.jsonl", panel, 4, case_source=source)
    run_policy_batch(event_ids, lambda: learned, out_dir / "learned_classifier.jsonl", panel, 4, case_source=source)
    first = [c for c in build_area_cases(event_ids[0], panel, bundle=bundle) if c.evidence.get("identifiable")]
    ids = sorted(c.area_id for c in first)
    chosen = sorted(np.random.default_rng(seed).choice(ids, size=min(memory_areas, len(ids)), replace=False).tolist())
    (out_dir / "memory_areas.json").write_text(json.dumps(chosen), encoding="utf-8")
    areas = {e: chosen for e in event_ids}
    tools = {"learned_estimate": learned.as_tool()}
    for name, drop in (("llm_with_memory", ()), ("llm_without_memory", ("memory",))):
        run_policy_batch(
            event_ids,
            lambda drop=drop: LLMMechanismPolicy(
                make_client(), extra_tools=tools, tool_notes=LEARNED_NOTE, drop_tools=drop
            ),
            out_dir / f"{name}.jsonl",
            panel,
            workers,
            areas=areas,
            case_source=source,
        )
    raw = {
        n: pd.DataFrame(list(load_batch_records(out_dir / f"{n}.jsonl").values()))
        for n in ("fixed_order", "learned_classifier", "llm_with_memory", "llm_without_memory")
    }
    # a case without an answer counts as unidentifiable (``scored_records``); the counts are reported as well
    frames = {n: scored_records(f) for n, f in raw.items()}
    summary: Dict[str, Any] = {
        "memory_areas": len(chosen),
        "unresolved_errors": {n: int(f["error"].notna().sum()) if "error" in f else 0 for n, f in raw.items()},
        "distribution": {},
        "memory_agreement": {},
    }
    for name, frame in frames.items():
        summary["distribution"][name] = {
            e: g["mechanism"].value_counts().to_dict() for e, g in frame.groupby("event_id")
        }
    pair = frames["llm_with_memory"].merge(
        frames["llm_without_memory"], on=["event_id", "area_id"], suffixes=("_with", "_without")
    )
    for e in event_ids:
        g = pair[pair["event_id"] == e]
        summary["memory_agreement"][e] = (
            float((g["mechanism_with"] == g["mechanism_without"]).mean()) if len(g) else None
        )
    return summary


def _panel_cells(panel: str, bundle=None) -> Optional[pd.DataFrame]:
    """The panel's cell table (from the data bundle), or None when the panel is not available."""
    from urban_resilience.data import default_beijing_bundle

    try:
        return (bundle or default_beijing_bundle()).load_panel(panel).cells
    except FileNotFoundError:
        return None


def areas_with_records(spec, text, panel: str = "1000m", panel_cells: Optional[pd.DataFrame] = None) -> set:
    """Ids of the areas with at least one impact record in the event's analysis window (nearest area within
    ``text_evidence.MAX_KM``). Coordinates come from the panel, else from the event's target table."""
    from urban_resilience.grid.targets import TARGETS_DIR

    cells = panel_cells
    tpath = TARGETS_DIR / spec.event_id / panel / "units.csv"
    if tpath.is_file():
        units = pd.read_csv(tpath, index_col="unit_id", dtype={"unit_id": str})
        if cells is None or len(units.index.intersection(cells.index)) == 0:
            cells = units[["longitude", "latitude"]]
    if cells is None:
        return set()
    matched = text.impacts_by_area(spec.onset, spec.shock_end + pd.Timedelta(hours=spec.horizon_hours), cells)
    return set(matched["area_id"].astype(str))


def impacts_in_window(spec, text) -> bool:
    """Whether the impact ledger has any record reported in the event's analysis window (no spatial matching)."""
    if text is None or text.impacts.empty:
        return False
    tz = text.impacts["report_time"].dt.tz

    def _to_tz(value) -> pd.Timestamp:
        ts = pd.Timestamp(value)
        return ts.tz_localize(tz) if ts.tzinfo is None else ts.tz_convert(tz)

    onset = _to_tz(spec.onset)
    end = _to_tz(spec.shock_end) + pd.Timedelta(hours=spec.horizon_hours)
    times = text.impacts["report_time"]
    return bool(((times >= onset) & (times <= end)).any())


def external_llm_arm(
    event_ids: Sequence[str],
    out_dir: Path,
    make_client: Callable[[], Any],
    learned,
    text,
    panel: str = "1000m",
    per_group: int = EXTERNAL_PER_GROUP,
    seed: int = 0,
    workers: int = 8,
    bundle=None,
) -> Dict[str, Any]:
    """Exploratory arm (addendum 12): the main LLM agent without impact records (warnings only, no memory), on areas
    sampled by impact-record status, so the external check includes an LLM that has not seen the records.

    Per event with records in its window: up to ``per_group`` identifiable areas with a record and as many without
    (seed 0). Sampling by record status, not by outcome, keeps each group's share of beyond-city diagnoses unbiased.
    """
    from urban_resilience.grid.mechanism_agent import (
        LEARNED_NOTE,
        LLMMechanismPolicy,
        build_area_cases,
        run_policy_batch,
    )
    from urban_resilience.data import default_beijing_bundle

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if text is None or text.impacts.empty:
        return {"status": "impact ledger not connected"}
    data_bundle = bundle or default_beijing_bundle()
    specs = {e.event_id: e for e in data_bundle.events.load_events(eligible_only=False)}
    panel_cells = _panel_cells(panel, data_bundle)
    design: Dict[str, Dict[str, int]] = {}
    sample: Dict[str, List[str]] = {}
    for event_id in event_ids:
        with_record = areas_with_records(specs[event_id], text, panel, panel_cells)
        if not with_record:
            design[event_id] = {"with_record": 0, "without_record": 0}
            continue
        ids = sorted(c.area_id for c in build_area_cases(event_id, panel, bundle=data_bundle) if c.evidence.get("identifiable"))
        rng = np.random.default_rng([seed, zlib.crc32(event_id.encode())])
        pools = {
            "with_record": [a for a in ids if a in with_record],
            "without_record": [a for a in ids if a not in with_record],
        }
        chosen: List[str] = []
        for group, pool in pools.items():
            take = min(per_group, len(pool))
            chosen += sorted(rng.choice(pool, size=take, replace=False).tolist()) if take else []
            design.setdefault(event_id, {})[group] = take
        if chosen:
            sample[event_id] = sorted(chosen)
    (out_dir / f"{EXTERNAL_ARM}_sample.json").write_text(
        json.dumps({"design": design, "areas": sample}, indent=2), encoding="utf-8"
    )
    if sample:
        tools = {"learned_estimate": learned.as_tool()}
        run_policy_batch(
            list(sample),
            lambda: LLMMechanismPolicy(
                make_client(), extra_tools=tools, tool_notes=LEARNED_NOTE, drop_tools=("memory",)
            ),
            out_dir / f"{EXTERNAL_ARM}.jsonl",
            panel,
            workers,
            areas=sample,
            case_source=lambda e, memory: build_area_cases(
                e, panel, memory, text=text, include_impacts=False, bundle=data_bundle
            ),
        )
    return {"design": design, "areas": sum(len(v) for v in sample.values()), "sample": sample}


def external_check(
    event_ids: Sequence[str],
    diagnoses: Dict[str, pd.DataFrame],
    text,
    panel: str = "1000m",
    saw_impacts: Sequence[str] = (),
    bundle=None,
) -> Dict[str, Any]:
    """Areas with vs without impact records: share diagnosed as a loss beyond the city, per policy (addendum 10)."""
    from scipy.stats import fisher_exact

    from urban_resilience.grid.mechanism_agent import scored_records
    from urban_resilience.data import default_beijing_bundle

    if text is None or text.impacts.empty:
        return {"status": "impact ledger not connected"}
    data_bundle = bundle or default_beijing_bundle()
    panel_cells = _panel_cells(panel, data_bundle)
    specs = {e.event_id: e for e in data_bundle.events.load_events(eligible_only=False)}
    out: Dict[str, Any] = {"saw_impact_records": list(saw_impacts), "events": {}}
    for event_id in event_ids:
        with_record = areas_with_records(specs[event_id], text, panel, panel_cells)
        per_policy = {}
        for name, frame in diagnoses.items():
            frame = scored_records(frame)  # a case without an answer counts as unidentifiable (not beyond the city)
            d = frame[frame["event_id"] == event_id]
            has = d["area_id"].astype(str).isin(with_record)
            beyond = d["mechanism"].isin(BEYOND_CITY)
            table = [
                [int((has & beyond).sum()), int((has & ~beyond).sum())],
                [int((~has & beyond).sum()), int((~has & ~beyond).sum())],
            ]
            share_with = table[0][0] / max(1, sum(table[0]))
            share_without = table[1][0] / max(1, sum(table[1]))
            _, p = fisher_exact(table) if all(sum(r) > 0 for r in table) else (np.nan, np.nan)
            per_policy[name] = {
                "table": table,
                "share_with_record": share_with,
                "share_without_record": share_without,
                "rate_ratio": share_with / share_without if share_without > 0 else None,
                "fisher_p": float(p) if np.isfinite(p) else None,
                "saw_impact_records": name in saw_impacts,
            }
        out["events"][event_id] = {"areas_with_record": len(with_record), "policies": per_policy}
    return out


# ---------------------------------------------------------------------------------------------------------------
# orchestration
# ---------------------------------------------------------------------------------------------------------------


def run_test(
    make_client: Callable[[], Any],
    rehearsal: bool = False,
    confirm: bool = False,
    per_stratum: Optional[int] = None,
    memory_areas: Optional[int] = None,
    workers: int = 8,
    n_boot: Optional[int] = None,
    out_root: Optional[Path] = None,
    model_label: str = "",
    exploratory: bool = True,
    bundle=None,
    accept_errors: bool = False,
) -> Dict[str, Any]:
    """Runs (or rehearses) the pre-registered test; returns the manifest, or only the estimate without ``confirm``.

    ``exploratory`` adds the arms registered in addendum 12 (single-shot LLM baseline in E3; the LLM agent without
    impact records for the external check). They are reported apart and do not enter any pre-registered decision.

    Every report scores a case without an answer as a failure of its policy (addendum of 2026-12-15). A test run with
    such cases left (``unresolved_errors``) is not closed: it stays ``started`` and raises, so that running it again
    retries them; ``accept_errors`` closes it anyway, with the cases counted as failures and listed in the manifest.
    """
    from datetime import datetime

    from urban_resilience.data import default_beijing_bundle
    from urban_resilience.grid.injection import E4_VARIANTS, run_llm_semi_synthetic, train_learned_policy

    data_bundle = bundle or default_beijing_bundle()
    events = list(CALIBRATION_EVENTS) if rehearsal else test_event_ids(bundle=data_bundle)
    if not events:
        raise RuntimeError("No eligible test event in the registry: integrate the test-period data first.")
    if not rehearsal and (per_stratum not in (None, PER_STRATUM) or memory_areas not in (None, MEMORY_AREAS)):
        raise ValueError(
            f"The pre-registered test run uses per_stratum={PER_STRATUM} and memory_areas={MEMORY_AREAS} "
            f"(got {per_stratum}, {memory_areas}); other sample sizes are for rehearsals only"
        )
    per_stratum = per_stratum or (1 if rehearsal else PER_STRATUM)
    memory_areas = memory_areas or (5 if rehearsal else MEMORY_AREAS)
    n_boot = n_boot or (50 if rehearsal else 1000)
    external_per_group = 2 if rehearsal else EXTERNAL_PER_GROUP
    hard_budget = 5 if rehearsal else HARD_CASE_BUDGET
    text = data_bundle.text_evidence.load_text_evidence()
    n_variants = sum(1 for v in E4_VARIANTS.values() if not v.get("needs_text") or text.connected)
    specs = {e.event_id: e for e in data_bundle.events.load_events(eligible_only=False)}
    external_events = [e for e in events if impacts_in_window(specs[e], text)] if exploratory else []
    estimate = estimate_llm_cases(
        len(events),
        per_stratum,
        n_variants,
        memory_areas,
        single_shot=exploratory,
        external_cases=2 * external_per_group * len(external_events),
        hard_cases=hard_budget * len(events),
    )
    if not rehearsal and not confirm:
        return {"status": "not_started", "events": events, "estimate": estimate}
    git = git_state()
    if not rehearsal and git["dirty"]:
        raise RuntimeError("Uncommitted changes in tracked files: commit them before the test run.")
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(out_root) if out_root else (REHEARSAL_ROOT / stamp if rehearsal else TEST_ROOT)
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    manifest: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.is_file() else {}
    if manifest.get("status") == "finished" and not rehearsal:
        raise RuntimeError(f"The test run already finished ({manifest.get('finished_at')}); it runs only once.")
    calibration_inputs = {
        p.name: sha256_file(p)
        for p in (CALIBRATION_SYNTHETIC / "truth.csv", CALIBRATION_SYNTHETIC / "tool_features.csv.gz")
        if p.is_file()
    }
    run_state = {
        "mode": "rehearsal" if rehearsal else "test",
        "events": events,
        "model": model_label,
        "per_stratum": per_stratum,
        "memory_areas": memory_areas,
        "hard_case_budget": hard_budget,
        "n_boot": n_boot,
        "text_sources": text.sources,
        "calibration_inputs": calibration_inputs,
        # addendum 12 (recording only): every input's hash and the LLM settings
        "inputs_sha256": input_hashes(events),
        "llm_settings": llm_settings(model_label),
        "exploratory_arms": (["single_shot", EXTERNAL_ARM] if exploratory else []),
    }
    if manifest.get("status") == "started" and not rehearsal:
        # a resumed run must finish what was started: same code, inputs and settings, or the outputs would mix runs
        changed = resume_mismatches(manifest, run_state, git)
        if changed:
            raise RuntimeError(
                "The interrupted test run was started with a different "
                + ", ".join(changed)
                + "; resume it with the original commit, inputs and settings (see manifest.json)."
            )
    manifest.setdefault("started_at", datetime.now().astimezone().isoformat())
    manifest.setdefault("resumed_at", [])
    if manifest.get("status") == "started":
        manifest["resumed_at"].append(datetime.now().astimezone().isoformat())
    manifest.update(
        {
            "status": "started",
            **run_state,
            "git": git,
            "estimate": estimate,
            "text_connected": text.connected,
            "environment": environment(),
        }
    )
    write_text_atomic(manifest_path, json.dumps(manifest, indent=2, default=str))

    results: Dict[str, Any] = {}
    results["h_a"] = hypothesis_a(events, out / "h_a", rehearsal, n_boot, bundle=data_bundle)
    (out / "e1.json").write_text(json.dumps(e1_summary(events), indent=2, default=float), encoding="utf-8")
    e3 = run_llm_semi_synthetic(
        events,
        make_client,
        out / "e3",
        CALIBRATION_SYNTHETIC,
        per_stratum=per_stratum,
        workers=workers,
        scale_m=1000,
        leave_host_out=rehearsal,
        n_boot=n_boot,
        variants=E4_VARIANTS,
        text=text,
        single_shot=exploratory,
        bundle=data_bundle,
    )
    results["e3_primary"] = e3["primary_llm_vs_learned"]
    results["e4"] = e3["ablations_vs_main"]
    hard = hard_case_test(
        events,
        out / "hard_cases",
        make_client,
        rehearsal,
        budget=hard_budget,
        n_boot=n_boot,
        workers=workers,
        bundle=data_bundle,
    )
    results["h_b_hard_cases"] = {k: hard[k] for k in ("primary", "llm_errors_unresolved", "llm_rejections_by_type")}
    if exploratory:
        results["exploratory"] = {"e3": e3.get("exploratory")}
    learned = train_learned_policy(CALIBRATION_SYNTHETIC)
    real = real_event_diagnoses(
        events, out / "real", make_client, learned, text, memory_areas, workers=workers, bundle=data_bundle
    )
    (out / "real" / "summary.json").write_text(json.dumps(real, indent=2, default=float), encoding="utf-8")
    from urban_resilience.grid.mechanism_agent import load_batch_records

    diagnoses = {
        n: pd.DataFrame(list(load_batch_records(out / "real" / f"{n}.jsonl").values()))
        for n in ("fixed_order", "learned_classifier", "llm_with_memory", "llm_without_memory")
    }
    if exploratory and external_events:
        arm = external_llm_arm(
            external_events,
            out / "real",
            make_client,
            learned,
            text,
            per_group=external_per_group,
            workers=workers,
            bundle=data_bundle,
        )
        results.setdefault("exploratory", {})["external_arm"] = {k: v for k, v in arm.items() if k != "sample"}
        picked = {(e, a) for e, areas in arm.get("sample", {}).items() for a in areas}
        if picked:
            diagnoses[EXTERNAL_ARM] = pd.DataFrame(
                list(load_batch_records(out / "real" / f"{EXTERNAL_ARM}.jsonl").values())
            )
            for name in ("fixed_order", "learned_classifier"):  # the same areas, for a like-for-like comparison
                frame = diagnoses[name]
                keep = [(e, a) in picked for e, a in zip(frame["event_id"], frame["area_id"].astype(str))]
                diagnoses[f"{name}@{EXTERNAL_ARM}_sample"] = frame[keep]
    saw = ["llm_with_memory", "llm_without_memory"] if not text.impacts.empty else []
    (out / "external_check.json").write_text(
        json.dumps(external_check(events, diagnoses, text, saw_impacts=saw, bundle=data_bundle), indent=2, default=float),
        encoding="utf-8",
    )
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    errors = unresolved_errors(out)
    manifest["unresolved_errors"] = errors
    if errors and not rehearsal:
        if not accept_errors:
            write_text_atomic(manifest_path, json.dumps(manifest, indent=2, default=str))
            raise RuntimeError(
                f"{sum(errors.values())} LLM cases still have no answer after the retries ({errors}). The run stays "
                "open: run the same command again later to retry them, or add --accept-errors to close it with these "
                "cases counted as LLM failures."
            )
        manifest["accepted_unresolved_errors"] = True
    manifest["served_models"] = served_models(out)
    manifest["outputs_sha256"] = {
        str(p.relative_to(out)).replace("\\", "/"): sha256_file(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    manifest.update({"status": "finished", "finished_at": datetime.now().astimezone().isoformat()})
    write_text_atomic(manifest_path, json.dumps(manifest, indent=2, default=str))
    return manifest
