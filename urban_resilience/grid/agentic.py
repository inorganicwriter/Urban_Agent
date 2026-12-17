"""Grid-level agentic layer: triage hard units, resolve them with diagnostic tools, compare controllers (H-B).

Division of labour (see docs/agentic_layer_design.md):

1. A learned model (LightGBM, features E+B+M+H) predicts every unit out-of-fold. Numeric prediction for ~11k units
   is not delegated to an LLM.
2. **Triage** flags the units where a fixed pipeline acts blindly: metric ambiguity, model conflict, neighbourhood
   conflict, insufficient pre-event evidence. A fixed budget of cases per event is passed on.
3. A **controller** resolves each case by calling deterministic diagnostic tools (pre-event data only) and returning
   one decision: ``keep`` the base prediction, ``adjust`` it (bounded to one ``pred_sd``: the s.d. of the base
   predictions over the event's units), or ``abstain``.
4. Controllers share tools, budget and decision bounds and differ only in orchestration: fixed order, random order,
   learned (non-LLM) router, LLM agent. Every number an LLM cites must match a recorded tool output, otherwise the
   decision is rejected and the base prediction kept (anti-fabrication).
5. The pre-registered comparison (addendum 4): on the cases neither controller withheld, the LLM agent's MAE gain over
   the base model minus that of the best non-LLM controller, with a paired bootstrap over cases
   (``compare_controllers``). ``run_hard_case_batch`` runs the LLM agent resumably, with a trace per case.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from urban_resilience.grid.evaluation import EventData, spearman, within_event_predictions

ACTIONS = ("keep", "adjust", "abstain")
DEFAULT_BUDGET = 200
MAX_TOOL_CALLS = 6


# --------------------------------------------------------------------------------------------- cases and triage
@dataclass
class UnitCase:
    unit_id: str
    base_pred: float
    pred_a: float  # model A (no mobility) prediction: disagreement with base = model conflict
    neighbour_pred: float  # mean base prediction of the k nearest units
    # s.d. of the base predictions over all of the event's units: the scale of every gap and the bound of an
    # adjustment. Not a residual s.d., which would need the observed outcome; stored as "residual_sd" before 2026-12-15.
    pred_sd: float
    features: Dict[str, float]
    flags: List[str] = field(default_factory=list)
    priority: float = 0.0
    event_context: Dict[str, Any] = field(default_factory=dict)


def build_cases(
    data: EventData,
    target: str,
    budget: int = DEFAULT_BUDGET,
    kind: str = "lightgbm",
    k_neighbours: int = 8,
    predictions: Optional[Dict[str, np.ndarray]] = None,
) -> tuple[List[UnitCase], Dict[str, np.ndarray]]:
    """Base predictions for all units plus the ``budget`` highest-priority flagged cases."""
    frame = data.frame
    preds = predictions or within_event_predictions(data, target, kind)
    base, pred_a = preds["A+M"], preds["A"]
    xy = frame[["x_km", "y_km"]].to_numpy()
    _, idx = cKDTree(xy).query(xy, k=k_neighbours + 1)
    neighbour = np.nanmean(base[idx[:, 1:]], axis=1)
    spread = np.nanstd(base) or 1.0
    conflict_model = np.abs(base - pred_a) / spread
    conflict_neighbour = np.abs(base - neighbour) / spread

    def col(name):
        return frame[name].to_numpy(dtype=float) if name in frame else np.full(len(frame), np.nan)

    entropy, divergence = col("m_entropy_workday"), col("m_daytype_divergence")
    ambiguous = (entropy >= np.nanquantile(entropy, 2 / 3)) & (divergence >= np.nanquantile(divergence, 2 / 3))
    valid_days, rain_days, rain_resp = col("m_valid_days"), col("h_rain_days"), col("h_rain_response")
    # Relative to the event: an event-wide data shortage (e.g. a short pre-event record) is not a unit property.
    median_valid = float(np.nanmedian(valid_days)) if np.isfinite(valid_days).any() else np.nan
    event_has_history = bool(np.nanmax(rain_days) > 0) if np.isfinite(rain_days).any() else False
    insufficient = (valid_days < 0.5 * median_valid) | (event_has_history & ~np.isfinite(rain_resp))
    flags = {
        "model_conflict": conflict_model >= np.nanquantile(conflict_model, 0.95),
        "neighbour_conflict": conflict_neighbour >= np.nanquantile(conflict_neighbour, 0.95),
        "metric_ambiguity": ambiguous,
        "insufficient_evidence": insufficient,
    }
    score = (
        sum(v.astype(float) for v in flags.values()) + np.nan_to_num(conflict_model) + np.nan_to_num(conflict_neighbour)
    )
    any_flag = np.logical_or.reduce(list(flags.values()))
    order = [i for i in np.argsort(-score) if any_flag[i]][:budget]
    event_context = {c: float(frame[c].iloc[0]) for c in ("e_weekend", "e_onset_hour", "e_shock_hours") if c in frame}
    event_context.update({"median_valid_days": median_valid, "event_has_rain_history": event_has_history})
    cases = []
    feature_cols = [c for c in frame.columns if c[:2] in ("m_", "h_", "b_", "e_")]
    for i in order:
        cases.append(
            UnitCase(
                unit_id=str(frame.index[i]),
                base_pred=float(base[i]),
                pred_a=float(pred_a[i]),
                neighbour_pred=float(neighbour[i]),
                pred_sd=float(spread),
                features={c: float(frame[c].iloc[i]) for c in feature_cols},
                flags=[name for name, mask in flags.items() if mask[i]],
                priority=float(score[i]),
                event_context=event_context,
            )
        )
    return cases, preds


# --------------------------------------------------------------------------------------------- tools and ledger
def _tool_data_sufficiency(case: UnitCase) -> Dict[str, Any]:
    f = case.features
    valid = f.get("m_valid_days", np.nan)
    median_valid = case.event_context.get("median_valid_days", np.nan)
    has_history = bool(case.event_context.get("event_has_rain_history", False))
    missing_history = has_history and not np.isfinite(f.get("h_rain_response", np.nan))
    return {
        "valid_days": valid,
        "event_median_valid_days": median_valid,
        "missing_rain_history": missing_history,
        "insufficient": bool((valid < 0.5 * median_valid) or missing_history),
    }


def _tool_decompose_entropy(case: UnitCase) -> Dict[str, Any]:
    f = case.features
    wd, we, div = (
        f.get("m_entropy_workday", np.nan),
        f.get("m_entropy_weekend", np.nan),
        f.get("m_daytype_divergence", np.nan),
    )
    # High pooled entropy with high day-type divergence = concentrated day types mixed together, not true spreading.
    reading = "mixed_day_types" if (div > 0.05 and np.isfinite(we) and abs(wd - we) > 0.05) else "genuinely_dispersed"
    return {"entropy_workday": wd, "entropy_weekend": we, "daytype_divergence": div, "reading": reading}


def _tool_history_response(case: UnitCase) -> Dict[str, Any]:
    f = case.features
    return {
        "rain_response": f.get("h_rain_response", np.nan),
        "rain_days": f.get("h_rain_days", np.nan),
        "holiday_response": f.get("h_holiday_response", np.nan),
    }


def _tool_neighbourhood(case: UnitCase) -> Dict[str, Any]:
    return {
        "neighbour_mean_prediction": case.neighbour_pred,
        "base_prediction": case.base_pred,
        "gap_in_sd": (case.base_pred - case.neighbour_pred) / case.pred_sd,
        "neighbour_sync": case.features.get("m_neighbour_sync", np.nan),
    }


def _tool_model_disagreement(case: UnitCase) -> Dict[str, Any]:
    return {
        "with_mobility": case.base_pred,
        "without_mobility": case.pred_a,
        "gap_in_sd": (case.base_pred - case.pred_a) / case.pred_sd,
    }


def _tool_event_context(case: UnitCase) -> Dict[str, Any]:
    return {**case.event_context, "rain_total_mm": case.features.get("e_rain_total_mm", np.nan)}


TOOLS: Dict[str, Callable[[UnitCase], Dict[str, Any]]] = {
    "data_sufficiency": _tool_data_sufficiency,
    "decompose_entropy": _tool_decompose_entropy,
    "history_response": _tool_history_response,
    "neighbourhood": _tool_neighbourhood,
    "model_disagreement": _tool_model_disagreement,
    "event_context": _tool_event_context,
}
FIXED_ORDER = (
    "data_sufficiency",
    "model_disagreement",
    "neighbourhood",
    "decompose_entropy",
    "history_response",
    "event_context",
)


class ToolLedger:
    """Records every tool call; the only admissible source of numbers in a decision."""

    def __init__(self, case: UnitCase):
        self.case = case
        self.calls: Dict[str, Dict[str, Any]] = {}

    def call(self, tool: str) -> tuple[str, Dict[str, Any]]:
        if tool not in TOOLS:
            raise KeyError(f"Unknown tool {tool!r}")
        call_id = f"call_{len(self.calls) + 1}_{tool}"
        output = TOOLS[tool](self.case)
        self.calls[call_id] = {"tool": tool, "output": output}
        return call_id, output

    def outputs(self, tool: str) -> Optional[Dict[str, Any]]:
        for call in self.calls.values():
            if call["tool"] == tool:
                return call["output"]
        return None

    def verify(self, evidence: Sequence[Dict[str, Any]], tolerance: float = 1e-6) -> List[str]:
        """Problems with cited evidence (empty list = every cited number matches a recorded tool output)."""
        from urban_resilience.application import StrictEvidenceAuditor
        from urban_resilience.domain import EvidenceCitation, ToolRecord

        history = [ToolRecord(cid, c["tool"], c["output"]) for cid, c in self.calls.items()]
        citations = [
            EvidenceCitation(str(item.get("call_id", "")), str(item.get("key", "")), item.get("value"))
            for item in evidence
        ]
        return StrictEvidenceAuditor(numeric_tol=tolerance).verify_citations(citations, history)


# --------------------------------------------------------------------------------------------- decisions
@dataclass
class Decision:
    action: str
    value: float  # final prediction (base for keep; ignored for abstain)
    tools_called: List[str]
    rationale: str = ""
    rejected: bool = False
    # trace of an LLM decision (recording only): cited evidence, failed checks, rejection type, tool calls, exchange
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)
    # no_valid_final | unparseable_reply | unknown_action | citation_mismatch | missing_evidence | unresolved_error | ...
    rejection: Optional[str] = None
    calls: List[Dict[str, Any]] = field(default_factory=list)
    transcript: Optional[List[Dict[str, str]]] = None
    subagents: List[Dict[str, Any]] = field(default_factory=list)  # transcripts of delegated subagent sessions


def bounded(case: UnitCase, value: float) -> float:
    return float(np.clip(value, case.base_pred - case.pred_sd, case.base_pred + case.pred_sd))


def rule_decision(case: UnitCase, ledger: ToolLedger) -> Decision:
    """Deterministic resolution rule, applied only to the tool outputs that were actually obtained."""
    called = [c["tool"] for c in ledger.calls.values()]
    suff = ledger.outputs("data_sufficiency")
    if suff and suff["insufficient"]:
        return Decision("abstain", case.base_pred, called, "insufficient pre-event evidence")
    neigh = ledger.outputs("neighbourhood")
    if neigh and abs(neigh["gap_in_sd"]) > 1.0 and (neigh["neighbour_sync"] or 0) > 0.3:
        return Decision(
            "adjust",
            bounded(case, 0.5 * (case.base_pred + case.neighbour_pred)),
            called,
            "synchronised neighbourhood disagrees: shrink halfway to neighbours",
        )
    model = ledger.outputs("model_disagreement")
    entropy = ledger.outputs("decompose_entropy")
    if model and entropy and entropy["reading"] == "mixed_day_types" and abs(model["gap_in_sd"]) > 1.0:
        return Decision(
            "adjust",
            bounded(case, 0.5 * (case.base_pred + case.pred_a)),
            called,
            "entropy reflects mixed day types: discount rhythm-driven prediction",
        )
    return Decision("keep", case.base_pred, called, "no actionable evidence")


class FixedPolicy:
    name = "fixed_order"

    def decide(self, case: UnitCase) -> Decision:
        ledger = ToolLedger(case)
        for tool in FIXED_ORDER:
            ledger.call(tool)
        return rule_decision(case, ledger)


class RandomPolicy:
    """Random subset and order of tools (same call budget distribution as an agent), then the same rule."""

    name = "random_order"

    def __init__(self, seed: int = 0, calls: int = 3):
        self.rng = np.random.default_rng(seed)
        self.calls = calls

    def decide(self, case: UnitCase) -> Decision:
        ledger = ToolLedger(case)
        for tool in self.rng.permutation(list(TOOLS))[: self.calls]:
            ledger.call(str(tool))
        return rule_decision(case, ledger)


CANDIDATE_CORRECTIONS = {
    "keep": lambda c: c.base_pred,
    "toward_neighbours": lambda c: bounded(c, 0.5 * (c.base_pred + c.neighbour_pred)),
    "toward_no_mobility": lambda c: bounded(c, 0.5 * (c.base_pred + c.pred_a)),
}


def _router_features(case: UnitCase) -> List[float]:
    f = case.features
    return [
        (case.base_pred - case.neighbour_pred) / case.pred_sd,
        (case.base_pred - case.pred_a) / case.pred_sd,
        f.get("m_neighbour_sync", np.nan),
        f.get("m_daytype_divergence", np.nan),
        f.get("m_entropy_workday", np.nan),
        f.get("m_valid_days", np.nan),
        f.get("h_rain_days", np.nan),
        f.get("m_log_volume", np.nan),
        *[
            float(flag in case.flags)
            for flag in ("model_conflict", "neighbour_conflict", "metric_ambiguity", "insufficient_evidence")
        ],
    ]


class LearnedRouter:
    """Non-LLM baseline (mixture-of-experts style): learns which correction helps from training cases."""

    name = "learned_router"

    def __init__(self, seed: int = 0):
        self.seed = seed
        self.model = None
        self.default = "keep"

    def fit(self, cases: Sequence[UnitCase], observed: Sequence[float]) -> "LearnedRouter":
        """``observed[i]`` is the outcome of ``cases[i]``. Aligned values, not a unit-keyed mapping: the same unit can
        be a case in several events, and a merged mapping would give it the outcome of only one of them."""
        import lightgbm as lgb

        if isinstance(observed, dict) or len(observed) != len(cases):
            raise ValueError("observed must hold one value per case, in the order of cases")

        x, y = [], []
        names = list(CANDIDATE_CORRECTIONS)
        for case, outcome in zip(cases, observed):
            errors = [abs(fn(case) - outcome) for fn in CANDIDATE_CORRECTIONS.values()]
            x.append(_router_features(case))
            y.append(int(np.argmin(errors)))
        if len(set(y)) < 2:
            self.default = names[y[0]] if y else "keep"
            return self
        self.model = lgb.LGBMClassifier(
            n_estimators=100, num_leaves=15, min_child_samples=20, random_state=self.seed, verbose=-1
        )
        cols = [f"f{i}" for i in range(len(x[0]))]
        self.feature_names = cols
        self.model.fit(pd.DataFrame(np.asarray(x, dtype=float), columns=cols), np.asarray(y))
        return self

    def decide(self, case: UnitCase) -> Decision:
        names = list(CANDIDATE_CORRECTIONS)
        if self.model is None:
            choice = self.default
        else:
            row = pd.DataFrame([_router_features(case)], columns=self.feature_names, dtype=float)
            choice = names[int(self.model.predict(row)[0])]
        value = CANDIDATE_CORRECTIONS[choice](case)
        return Decision("keep" if choice == "keep" else "adjust", value, [], f"router chose {choice}")


SYSTEM_PROMPT = """You resolve hard cases in an urban resilience model. A learned model predicted how much activity a
1 km grid cell will lose in a rain event (excess cumulative loss, higher = worse). This cell was flagged because
{flags}. Use the diagnostic tools to decide whether the base prediction should be kept, adjusted (within
[base - sd, base + sd]) or withheld (abstain) because the evidence cannot support any prediction.

Tools: {tools}. Reply with exactly one JSON object per turn:
  {{"action": "call_tool", "tool": "<name>"}}
  {{"action": "final", "decision": "keep|adjust|abstain", "value": <number, required for adjust>,
    "evidence": [{{"call_id": "...", "key": "...", "value": <copied exactly from the tool output>}}],
    "rationale": "<one sentence>"}}
Every number you rely on must be cited from a tool output. At most {max_calls} tool calls."""


class LLMAgentPolicy:
    """ReAct-style LLM controller with anti-fabrication checks on its final decision.

    Orchestrated by the three-layer harness (``domain.ToolRegistry`` + ``application.AgentLoop`` +
    ``adapters.JsonLLMModelAdapter``), with optional ``subagents`` delegation.
    """

    name = "llm_agent"

    def __init__(self, client, max_calls: int = MAX_TOOL_CALLS, subagents: Optional[Sequence[Any]] = None):
        self.client = client
        self.max_calls = max_calls
        self.subagents = list(subagents or ())
        self.rejections = 0

    def decide(self, case: UnitCase) -> Decision:
        from urban_resilience.adapters import JsonLLMModelAdapter, unit_case_to_context
        from urban_resilience.application import AgentLoop, LoopConfig
        from urban_resilience.domain import ToolRegistry

        registry = ToolRegistry()
        for name, fn in TOOLS.items():
            registry.register_fn(name, lambda _ctx, _fn=fn: _fn(case))
        tool_names = list(TOOLS) + [s.name for s in self.subagents]
        loop = AgentLoop(
            model=JsonLLMModelAdapter(self.client, decision_field="decision"),
            tools=registry,
            config=LoopConfig(
                max_tool_calls=self.max_calls,
                valid_decisions=ACTIONS,
                fallback_decision="keep",
                decisions_exempt_from_evidence={"keep"},
                unknown_decision_reason="unknown_action",
            ),
            subagents=self.subagents,
        )
        res = loop.run(
            context=unit_case_to_context(case),
            system_prompt=SYSTEM_PROMPT.format(
                flags=", ".join(case.flags), tools=", ".join(tool_names), max_calls=self.max_calls
            ),
            initial_user_message=json.dumps(
                {"unit_id": case.unit_id, "base_prediction": case.base_pred, "sd": case.pred_sd}
            ),
        )
        called = [r.tool_name for r in res.tool_records]
        calls = [{"call_id": r.call_id, "tool": r.tool_name, "output": r.output} for r in res.tool_records]
        transcript = [{"role": m.role, "content": m.content} for m in res.conversation.messages]
        subagents = res.subagent_transcripts()
        cited = (
            [{"call_id": c.call_id, "key": c.key, "value": c.value} for c in res.final_response.citations]
            if res.final_response is not None
            else []
        )
        if res.rejected:
            self.rejections += 1
            return Decision(
                "keep",
                case.base_pred,
                called,
                res.rationale,
                True,
                evidence=cited,
                problems=list(res.problems),
                rejection=res.rejection_reason,
                calls=calls,
                transcript=transcript,
                subagents=subagents,
            )
        if res.decision == "adjust":
            value = res.final_response.payload.get("value") if res.final_response is not None else None
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                self.rejections += 1
                return Decision(
                    "keep",
                    case.base_pred,
                    called,
                    "rejected: adjust without value",
                    True,
                    evidence=cited,
                    rejection="adjust_without_value",
                    calls=calls,
                    transcript=transcript,
                )
            return Decision(
                "adjust",
                bounded(case, float(value)),
                called,
                res.rationale,
                evidence=cited,
                calls=calls,
                transcript=transcript,
                subagents=subagents,
            )
        return Decision(
            res.decision,
            case.base_pred,
            called,
            res.rationale,
            evidence=cited,
            calls=calls,
            transcript=transcript,
            subagents=subagents,
        )


# --------------------------------------------------------------------------------------------- evaluation
def score_policy(
    cases: Sequence[UnitCase], decisions: Sequence[Decision], observed: Dict[str, float]
) -> Dict[str, Any]:
    """Compare decisions with the base model on the flagged cases."""
    obs = np.array([observed[c.unit_id] for c in cases])
    base = np.array([c.base_pred for c in cases])
    final = np.array([d.value for d in decisions])
    abstain = np.array([d.action == "abstain" for d in decisions])
    kept = ~abstain
    base_err, final_err = np.abs(base - obs), np.abs(final - obs)
    return {
        "cases": len(cases),
        "abstain_share": float(abstain.mean()),
        "adjust_share": float(np.mean([d.action == "adjust" for d in decisions])),
        "mae_base_on_kept": float(base_err[kept].mean()) if kept.any() else float("nan"),
        "mae_final_on_kept": float(final_err[kept].mean()) if kept.any() else float("nan"),
        "mae_gain_on_kept": float(base_err[kept].mean() - final_err[kept].mean()) if kept.any() else float("nan"),
        "rho_base_on_kept": spearman(base[kept], obs[kept]) if kept.sum() > 10 else float("nan"),
        "rho_final_on_kept": spearman(final[kept], obs[kept]) if kept.sum() > 10 else float("nan"),
        # good abstention withholds cases the base model would have got wrong
        "abstained_base_mae_minus_kept": float(base_err[abstain].mean() - base_err[kept].mean())
        if abstain.any() and kept.any()
        else float("nan"),
        "mean_tool_calls": float(np.mean([len(d.tools_called) for d in decisions])),
        "rejected": int(sum(d.rejected for d in decisions)),
    }


def run_hb_calibration(
    target: str = "excess_cumulative_loss",
    panel: str = "1000m",
    budget: int = DEFAULT_BUDGET,
    llm_client=None,
) -> Dict[str, Any]:
    """Development-only comparison of controllers on the calibration events (diagnostic, not evidence).

    The learned router is trained on the cases of the other event group (events <= 10 days apart share a group).
    The LLM agent runs only when ``llm_client`` is given.
    """
    from urban_resilience.grid.evaluation import calibration_config, load_event_data

    config = calibration_config(panel)
    cases_by_event, observed_by_event = {}, {}
    for event in config.eval_events:
        data = load_event_data(event, panel)
        cases, _ = build_cases(data, target, budget)
        cases_by_event[event] = cases
        observed_by_event[event] = data.frame[target].astype(float).to_dict()
    results: Dict[str, Any] = {}
    for event, cases in cases_by_event.items():
        observed = observed_by_event[event]
        group = config.event_groups[event]
        train = [(c, e) for e, cs in cases_by_event.items() if config.event_groups[e] != group for c in cs]
        train_cases = [c for c, _ in train]
        train_obs = [observed_by_event[e][c.unit_id] for c, e in train]
        policies = [FixedPolicy(), RandomPolicy(seed=0), LearnedRouter().fit(train_cases, train_obs)]
        if llm_client is not None:
            policies.append(LLMAgentPolicy(llm_client))
        flag_counts = pd_value_counts([f for c in cases for f in c.flags])
        results[event] = {"flags": flag_counts}
        for policy in policies:
            decisions = [policy.decide(c) for c in cases]
            results[event][policy.name] = score_policy(cases, decisions, observed)
    return results


def pd_value_counts(items: Sequence[str]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for item in items:
        out[item] = out.get(item, 0) + 1
    return out


# --------------------------------------------------------------------------------------------- test-run support
NON_LLM_CONTROLLERS = ("fixed_order", "random_order", "learned_router")


def case_to_dict(case: UnitCase) -> Dict[str, Any]:
    """A case as plain JSON (cases are stored once so that a resumed run decides on exactly the same inputs)."""
    return json.loads(json.dumps(asdict(case), default=float))


def case_from_dict(item: Dict[str, Any]) -> UnitCase:
    """Inverse of ``case_to_dict`` (JSON nulls come back as NaN; case files written before 2026-12-15 name ``pred_sd``
    ``residual_sd``)."""

    def num(v):
        return float("nan") if v is None else v

    return UnitCase(
        unit_id=str(item["unit_id"]),
        base_pred=num(item["base_pred"]),
        pred_a=num(item["pred_a"]),
        neighbour_pred=num(item["neighbour_pred"]),
        pred_sd=num(item["pred_sd"] if "pred_sd" in item else item["residual_sd"]),  # older case files
        features={k: num(v) for k, v in item["features"].items()},
        flags=list(item.get("flags", [])),
        priority=num(item.get("priority", 0.0)),
        event_context={k: num(v) for k, v in item.get("event_context", {}).items()},
    )


def load_hard_case_records(path: Path) -> Dict[tuple, Dict[str, Any]]:
    """Latest record per (event_id, unit_id) of a hard-case run file; a later successful retry replaces an error."""
    from urban_resilience.adapters import JsonlSessionStore

    return JsonlSessionStore(path, subject_key="unit_id").load_records()


def run_hard_case_batch(
    cases_by_event: Dict[str, Sequence[UnitCase]],
    make_policy: Callable[[], Any],
    out_path: Path,
    workers: int = 8,
) -> pd.DataFrame:
    """Runs a controller over the hard cases of each event (events in order, cases in parallel threads).

    Backed by ``application.BatchRunner`` and ``adapters.JsonlSessionStore`` for resumable persistence and redaction.
    """
    from urban_resilience.adapters import JsonlSessionStore, redact_secrets
    from urban_resilience.application import BatchRunner

    store = JsonlSessionStore(out_path, subject_key="unit_id")

    def counters(policy) -> tuple[Dict[str, int], Dict[str, int]]:
        client = getattr(policy, "client", None)
        usage, served = getattr(client, "token_usage", None), getattr(client, "served_models", None)
        return (dict(usage) if isinstance(usage, dict) else {}), (dict(served) if isinstance(served, dict) else {})

    def items_for_event(event_id: str, _records: Dict[tuple, Dict[str, Any]]):
        return [(c.unit_id, c) for c in cases_by_event[event_id]]

    def execute_item(policy: Any, event_id: str, case: UnitCase):
        before, served_before = counters(policy)
        started = time.perf_counter()
        try:
            d, error = policy.decide(case), None
        except Exception as exc:  # recorded and retried on the next run
            d, error = None, redact_secrets(f"{type(exc).__name__}: {exc}")[:500]
        after, served_after = counters(policy)
        rec = {
            "event_id": event_id,
            "unit_id": case.unit_id,
            "policy": getattr(policy, "name", "policy"),
            "action": d.action if d else None,
            "value": d.value if d else None,
            "base_pred": case.base_pred,
            "flags": list(case.flags),
            "tools": list(d.tools_called) if d else [],
            "n_tools": len(d.tools_called) if d else 0,
            "rejected": bool(d.rejected) if d else None,
            "rejection": d.rejection if d else None,
            "rationale": redact_secrets(d.rationale) if d else "",
            "evidence": d.evidence if d else [],
            "problems": [redact_secrets(p) for p in d.problems] if d else [],
            "calls": d.calls if d else [],
            "tokens": {k: after[k] - before.get(k, 0) for k in after},
            "served_models": {
                k: v - served_before.get(k, 0) for k, v in served_after.items() if v != served_before.get(k, 0)
            },
            "seconds": round(time.perf_counter() - started, 3),
            "error": error,
        }
        trace = (
            {"event_id": event_id, "unit_id": case.unit_id, "messages": d.transcript}
            if d is not None and d.transcript is not None
            else None
        )
        if trace is not None and d.subagents:
            trace["subagents"] = d.subagents
        return rec, None, trace

    records = BatchRunner(store, workers=workers).run_events(
        list(cases_by_event), make_policy, items_for_event, execute_item
    )
    rows = [rec for (e, _), rec in records.items() if e in cases_by_event]
    return pd.DataFrame(rows)


def llm_decision_rows(records: pd.DataFrame, cases_by_event: Dict[str, Sequence[UnitCase]]) -> List[Dict[str, Any]]:
    """Decision rows of an LLM hard-case run for ``compare_controllers``, one per case of ``cases_by_event``.

    A case whose latest record still has an ``error`` (no answer after the retries) counts as a failure of the LLM:
    the base prediction is kept, exactly as for a rejected answer (addendum 4's fallback; addendum of 2026-12-15).
    A case without any record counts the same way, so no case drops out of the paired comparison."""
    latest = {(r["event_id"], r["unit_id"]): r for r in records.to_dict("records")} if len(records) else {}
    rows = []
    for event_id, cases in cases_by_event.items():
        for case in cases:
            rec = latest.get((event_id, case.unit_id))
            answered = rec is not None and (rec.get("error") is None or rec.get("error") != rec.get("error"))
            if answered:
                rows.append({k: rec[k] for k in ("event_id", "unit_id", "policy", "action", "value")})
            else:
                policy = rec.get("policy", "llm_agent") if rec is not None else "llm_agent"
                rows.append(
                    {
                        "event_id": event_id,
                        "unit_id": case.unit_id,
                        "policy": policy,
                        "action": "keep",
                        "value": case.base_pred,
                    }
                )
    return rows


def compare_controllers(
    decisions: pd.DataFrame,
    llm: str = "llm_agent",
    baselines: Sequence[str] = NON_LLM_CONTROLLERS,
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, Any]:
    """The pre-registered H-B comparison on hard cases (addendum 4).

    ``decisions`` has one row per (event_id, unit_id, policy) with ``action``, ``value``, ``base_pred`` and ``observed``.
    A case's gain is ``|base - observed| - |final - observed|`` (positive = the controller improved the base model);
    withheld cases (``abstain``) have no gain. The best non-LLM controller is the one with the highest mean gain on the
    cases it kept, pooled over events. The statistic is the mean of ``gain(LLM) - gain(best)`` over the cases both kept,
    with a 95% interval from ``n_boot`` bootstrap resamples of those cases (seeded): lower bound > 0 -> supported,
    upper bound < 0 -> not supported, otherwise inconclusive.
    """
    frame = decisions.copy()
    final = frame["value"].astype(float)
    kept = frame["action"] != "abstain"
    frame["gain"] = np.where(
        kept,
        np.abs(frame["base_pred"].astype(float) - frame["observed"]) - np.abs(final - frame["observed"]),
        np.nan,
    )
    gains = frame.set_index(["event_id", "unit_id", "policy"])["gain"].unstack("policy")  # one row per case
    summary = {
        p: {
            "cases": int((frame["policy"] == p).sum()),
            "kept": int(gains[p].notna().sum()) if p in gains else 0,
            "mean_gain_on_kept": float(gains[p].mean()) if p in gains and gains[p].notna().any() else float("nan"),
        }
        for p in [*baselines, llm]
    }
    available = [b for b in baselines if b in gains and gains[b].notna().any()]
    if llm not in gains or not available:
        return {"decision": "inconclusive", "reason": "missing controller results", "controllers": summary}
    best = max(available, key=lambda b: summary[b]["mean_gain_on_kept"])
    paired = (gains[llm] - gains[best]).dropna().to_numpy(dtype=float)
    out: Dict[str, Any] = {"best_non_llm": best, "cases_both_kept": int(len(paired)), "controllers": summary}
    if len(paired) == 0:
        return {**out, "decision": "inconclusive", "reason": "no case kept by both"}
    rng = np.random.default_rng(seed)
    boot = np.array([paired[rng.integers(0, len(paired), len(paired))].mean() for _ in range(n_boot)])
    low, high = (float(v) for v in np.percentile(boot, [2.5, 97.5]))
    decision = "supported" if low > 0 else "not_supported" if high < 0 else "inconclusive"
    return {**out, "mean_gain_difference": float(paired.mean()), "ci95": [low, high], "decision": decision}
