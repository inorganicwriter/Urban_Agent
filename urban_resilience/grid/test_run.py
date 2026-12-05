"""The one-shot pre-registered test run (pre-registration section 8, addenda 8-10) and its rehearsal.

``run_test`` evaluates the test events once and writes everything under ``outputs/grid/test_run/``:

* ``h_a/`` -- hypothesis A (``evaluation.evaluate`` in test mode, plus the placebo-benchmarked primary test);
* ``e1.json`` -- identifiability shares and the city-level shock loss per event (descriptive);
* ``e3/`` -- the semi-synthetic mechanism test with the LLM agent and the E4 ablations;
* ``real/`` -- diagnoses on the real test events: fixed rules and classifier on every area, the LLM agent with and
  without memory on a fixed sample of areas, and their agreement (descriptive);
* ``external_check.json`` -- areas with and without impact records (when the impact ledger is connected);
* ``manifest.json`` -- code commit, data and ledger hashes, settings, and the SHA-256 of every output file.

Prerequisites (data integration, not part of the run): the panels, event registry, targets and features have been
rebuilt with the test-period data (``prepare_beijing_data.py build-grid-panel``, ``build-grid-expanded``,
``build-grid-targets``, ``build-grid-features``). The test run refuses to start on a working tree with uncommitted
changes, refuses to run again once finished (an interrupted run resumes: every step is resumable), and asks for
explicit confirmation after printing its LLM case estimate. ``rehearsal=True`` runs the same steps on the
calibration events into ``outputs/grid/rehearsal/<time>/`` with small samples; ``ScriptedRuleClient`` stands in for
the LLM there, offline.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths

CALIBRATION_EVENTS = ("BJGRID_20230908_RAIN", "BJGRID_20230917_RAIN", "BJGRID_20240519_RAIN", "BJGRID_20240524_RAIN")
GRID = ProjectPaths.OUTPUTS_DIR / "grid"
TEST_ROOT = GRID / "test_run"
REHEARSAL_ROOT = GRID / "rehearsal"
CALIBRATION_SYNTHETIC = GRID / "evaluation" / "calibration" / "synthetic"
PER_STRATUM = 40  # addendum 8
MEMORY_AREAS = 150  # areas sampled once (seed 0) for the with/without-memory comparison on real events
TOKENS_PER_CASE = 7400  # calibration average, for the cost estimate only
BEYOND_CITY = ("local_exposure_loss", "functional_sensitivity_loss")


# ---------------------------------------------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------------------------------------------


def test_event_ids() -> List[str]:
    """Eligible events of the registry that are not calibration events."""
    from urban_resilience.grid.targets import load_grid_events

    return [e.event_id for e in load_grid_events() if e.event_id not in CALIBRATION_EVENTS]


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


def estimate_llm_cases(n_events: int, per_stratum: int, n_variants: int, memory_areas: int) -> Dict[str, int]:
    """Number of LLM cases and approximate tokens of a test run, for the confirmation step."""
    e3 = n_events * 6 * per_stratum * (1 + n_variants)
    real = memory_areas * n_events * 2
    return {
        "e3_e4_cases": e3,
        "real_event_cases": real,
        "total_cases": e3 + real,
        "approx_tokens": (e3 + real) * TOKENS_PER_CASE,
    }


class ScriptedRuleClient:
    """Offline stand-in for the LLM (rehearsals, tests): calls the rule tree's tools in order, then answers with the
    rule tree's conclusion, citing one recorded value. It exercises the agent loop without any network call."""

    ORDER = ("data_quality", "loss_profile", "redistribution", "postponement", "rain_exposure", "land_use")

    def __init__(self):
        self.token_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    def complete_json(self, messages: List[Dict[str, str]], **_: Any) -> Dict[str, Any]:
        from urban_resilience.grid.mechanism_agent import AreaCase, EvidenceLedger, rule_diagnosis

        tokens = sum(len(m.get("content", "")) for m in messages) // 4
        self.token_usage["prompt_tokens"] += tokens
        self.token_usage["total_tokens"] += tokens + 20
        self.token_usage["completion_tokens"] += 20
        outputs = []
        for m in messages[2:]:
            if m["role"] == "user":
                payload = json.loads(m["content"])
                outputs.append(
                    (payload["call_id"], {k: (float("nan") if v is None else v) for k, v in payload["output"].items()})
                )
        called = [cid.split("_", 2)[2] for cid, _ in outputs]
        for tool in self.ORDER:
            if tool not in called:
                return {"action": "call_tool", "tool": tool}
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


def e1_summary(event_ids: Sequence[str], panels: Sequence[str] = ("expanded", "2000m")) -> Dict[str, Any]:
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


def hypothesis_a(event_ids: Sequence[str], out_dir: Path, rehearsal: bool, n_boot: int) -> Dict[str, Any]:
    """H-A in test mode (train on calibration, evaluate on test events) and the placebo-benchmarked primary test."""
    from urban_resilience.grid.evaluation import (
        EvaluationConfig,
        _feature_context,
        calibration_config,
        combined_placebo_test,
        evaluate,
        placebo_benchmark,
    )

    out_dir = Path(out_dir)
    if rehearsal:
        config = calibration_config(n_boot=n_boot)
    else:
        groups = {e: e for e in [*CALIBRATION_EVENTS, *event_ids]}
        config = EvaluationConfig("test", "expanded", CALIBRATION_EVENTS, list(event_ids), groups, n_boot)
    result = evaluate(config, out_dir)
    ctx = _feature_context("expanded")
    events = result["eval_events"][:1] if rehearsal else result["eval_events"]
    benchmarks = [placebo_benchmark(e, "expanded", "cumulative_loss", "lightgbm", ctx) for e in events]
    combined = combined_placebo_test(benchmarks)
    (out_dir / "placebo_benchmark.json").write_text(
        json.dumps({"benchmarks": benchmarks, "combined": combined}, indent=2, default=float), encoding="utf-8"
    )
    return {
        "primary": combined,
        "tests": {
            k: {kk: v[kk] for kk in ("mean_delta_rho", "ci95", "p_holm", "decision")}
            for k, v in result["tests"].items()
        },
    }


def real_event_diagnoses(
    event_ids: Sequence[str],
    out_dir: Path,
    make_client: Callable[[], Any],
    learned,
    text=None,
    memory_areas: int = MEMORY_AREAS,
    seed: int = 0,
    panel: str = "2000m",
    workers: int = 8,
) -> Dict[str, Any]:
    """Fixed rules and classifier on every area; the LLM agent with and without memory on a fixed area sample."""
    from urban_resilience.grid.mechanism_agent import (
        LEARNED_NOTE,
        FixedMechanismPolicy,
        LLMMechanismPolicy,
        build_area_cases,
        load_batch_records,
        run_policy_batch,
    )

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source = lambda e, memory: build_area_cases(e, panel, memory, text=text)  # noqa: E731
    run_policy_batch(event_ids, FixedMechanismPolicy, out_dir / "fixed_order.jsonl", panel, 4, case_source=source)
    run_policy_batch(event_ids, lambda: learned, out_dir / "learned_classifier.jsonl", panel, 4, case_source=source)
    first = [c for c in build_area_cases(event_ids[0], panel) if c.evidence.get("identifiable")]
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
    frames = {
        n: pd.DataFrame(list(load_batch_records(out_dir / f"{n}.jsonl").values()))
        for n in ("fixed_order", "learned_classifier", "llm_with_memory", "llm_without_memory")
    }
    summary: Dict[str, Any] = {"memory_areas": len(chosen), "distribution": {}, "memory_agreement": {}}
    for name, frame in frames.items():
        ok = frame[frame["error"].isna()]
        summary["distribution"][name] = {e: g["mechanism"].value_counts().to_dict() for e, g in ok.groupby("event_id")}
    pair = frames["llm_with_memory"].merge(
        frames["llm_without_memory"], on=["event_id", "area_id"], suffixes=("_with", "_without")
    )
    pair = pair[pair["error_with"].isna() & pair["error_without"].isna()]
    for e in event_ids:
        g = pair[pair["event_id"] == e]
        summary["memory_agreement"][e] = (
            float((g["mechanism_with"] == g["mechanism_without"]).mean()) if len(g) else None
        )
    return summary


def external_check(
    event_ids: Sequence[str],
    diagnoses: Dict[str, pd.DataFrame],
    text,
    panel: str = "2000m",
    saw_impacts: Sequence[str] = (),
) -> Dict[str, Any]:
    """Areas with vs without impact records: share diagnosed as a loss beyond the city, per policy (addendum 10)."""
    from scipy.stats import fisher_exact

    from urban_resilience.grid.build import load_panel
    from urban_resilience.grid.targets import load_grid_events

    if text is None or text.impacts.empty:
        return {"status": "impact ledger not connected"}
    cells = load_panel(int(panel[:-1])).cells
    specs = {e.event_id: e for e in load_grid_events(eligible_only=False)}
    out: Dict[str, Any] = {"saw_impact_records": list(saw_impacts), "events": {}}
    for event_id in event_ids:
        spec = specs[event_id]
        matched = text.impacts_by_area(spec.onset, spec.shock_end + pd.Timedelta(hours=spec.horizon_hours), cells)
        with_record = set(matched["area_id"].astype(str))
        per_policy = {}
        for name, frame in diagnoses.items():
            d = (
                frame[(frame["event_id"] == event_id) & frame["error"].isna()]
                if "error" in frame
                else frame[frame["event_id"] == event_id]
            )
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
) -> Dict[str, Any]:
    """Runs (or rehearses) the pre-registered test; returns the manifest, or only the estimate without ``confirm``."""
    from datetime import datetime

    from urban_resilience.grid.injection import E4_VARIANTS, run_llm_semi_synthetic, train_learned_policy
    from urban_resilience.grid.text_evidence import TextEvidence

    events = list(CALIBRATION_EVENTS) if rehearsal else test_event_ids()
    if not events:
        raise RuntimeError("No eligible test event in the registry: integrate the test-period data first.")
    per_stratum = per_stratum or (1 if rehearsal else PER_STRATUM)
    memory_areas = memory_areas or (5 if rehearsal else MEMORY_AREAS)
    n_boot = n_boot or (50 if rehearsal else 1000)
    text = TextEvidence.load()
    n_variants = sum(1 for v in E4_VARIANTS.values() if not v.get("needs_text") or text.connected)
    estimate = estimate_llm_cases(len(events), per_stratum, n_variants, memory_areas)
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
    manifest.setdefault("started_at", datetime.now().astimezone().isoformat())
    manifest.setdefault("resumed_at", [])
    if manifest.get("status") == "started":
        manifest["resumed_at"].append(datetime.now().astimezone().isoformat())
    calibration_inputs = {
        p.name: sha256_file(p)
        for p in (CALIBRATION_SYNTHETIC / "truth.csv", CALIBRATION_SYNTHETIC / "tool_features.csv.gz")
        if p.is_file()
    }
    manifest.update(
        {
            "status": "started",
            "mode": "rehearsal" if rehearsal else "test",
            "events": events,
            "git": git,
            "model": model_label,
            "per_stratum": per_stratum,
            "memory_areas": memory_areas,
            "n_boot": n_boot,
            "estimate": estimate,
            "text_sources": text.sources,
            "text_connected": text.connected,
            "calibration_inputs": calibration_inputs,
        }
    )
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")

    results: Dict[str, Any] = {}
    results["h_a"] = hypothesis_a(events, out / "h_a", rehearsal, n_boot)
    (out / "e1.json").write_text(json.dumps(e1_summary(events), indent=2, default=float), encoding="utf-8")
    e3 = run_llm_semi_synthetic(
        events,
        make_client,
        out / "e3",
        CALIBRATION_SYNTHETIC,
        per_stratum=per_stratum,
        workers=workers,
        leave_host_out=rehearsal,
        n_boot=n_boot,
        variants=E4_VARIANTS,
        text=text,
    )
    results["e3_primary"] = e3["primary_llm_vs_learned"]
    results["e4"] = e3["ablations_vs_main"]
    learned = train_learned_policy(CALIBRATION_SYNTHETIC)
    real = real_event_diagnoses(events, out / "real", make_client, learned, text, memory_areas, workers=workers)
    (out / "real" / "summary.json").write_text(json.dumps(real, indent=2, default=float), encoding="utf-8")
    from urban_resilience.grid.mechanism_agent import load_batch_records

    diagnoses = {
        n: pd.DataFrame(list(load_batch_records(out / "real" / f"{n}.jsonl").values()))
        for n in ("fixed_order", "learned_classifier", "llm_with_memory", "llm_without_memory")
    }
    saw = ["llm_with_memory", "llm_without_memory"] if not text.impacts.empty else []
    (out / "external_check.json").write_text(
        json.dumps(external_check(events, diagnoses, text, saw_impacts=saw), indent=2, default=float), encoding="utf-8"
    )
    (out / "results.json").write_text(json.dumps(results, indent=2, default=float), encoding="utf-8")
    manifest["outputs_sha256"] = {
        str(p.relative_to(out)).replace("\\", "/"): sha256_file(p)
        for p in sorted(out.rglob("*"))
        if p.is_file() and p.name != "manifest.json"
    }
    manifest.update({"status": "finished", "finished_at": datetime.now().astimezone().isoformat()})
    manifest_path.write_text(json.dumps(manifest, indent=2, default=str), encoding="utf-8")
    return manifest
