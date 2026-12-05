"""Grid-level agentic layer: triage hard units, resolve them with diagnostic tools, compare controllers (H-B).

Division of labour (see docs/agentic_layer_design.md):

1. A learned model (LightGBM, features E+B+M+H) predicts every unit out-of-fold. Numeric prediction for ~11k units
   is not delegated to an LLM.
2. **Triage** flags the units where a fixed pipeline acts blindly: metric ambiguity, model conflict, neighbourhood
   conflict, insufficient pre-event evidence. A fixed budget of cases per event is passed on.
3. A **controller** resolves each case by calling deterministic diagnostic tools (pre-event data only) and returning
   one decision: ``keep`` the base prediction, ``adjust`` it (bounded to one residual s.d.), or ``abstain``.
4. Controllers share tools, budget and decision bounds and differ only in orchestration: fixed order, random order,
   learned (non-LLM) router, LLM agent. Every number an LLM cites must match a recorded tool output, otherwise the
   decision is rejected and the base prediction kept (anti-fabrication).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np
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
    residual_sd: float  # local scale for bounded adjustments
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
                residual_sd=float(spread),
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
        "gap_in_sd": (case.base_pred - case.neighbour_pred) / case.residual_sd,
        "neighbour_sync": case.features.get("m_neighbour_sync", np.nan),
    }


def _tool_model_disagreement(case: UnitCase) -> Dict[str, Any]:
    return {
        "with_mobility": case.base_pred,
        "without_mobility": case.pred_a,
        "gap_in_sd": (case.base_pred - case.pred_a) / case.residual_sd,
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
        problems = []
        for item in evidence:
            call = self.calls.get(item.get("call_id"))
            if call is None:
                problems.append(f"unknown call_id {item.get('call_id')!r}")
                continue
            if item.get("key") not in call["output"]:
                problems.append(f"{item.get('call_id')} has no key {item.get('key')!r}")
                continue
            recorded = call["output"][item["key"]]
            cited = item.get("value")
            if isinstance(recorded, (int, float, np.floating)) and not isinstance(recorded, bool):
                if not isinstance(cited, (int, float)) or not (
                    (np.isnan(recorded) and np.isnan(cited))
                    or abs(float(cited) - float(recorded)) <= tolerance * max(1.0, abs(recorded))
                ):
                    problems.append(f"{item['call_id']}.{item['key']}: cited {cited!r} != recorded {recorded!r}")
            elif cited != recorded:
                problems.append(f"{item['call_id']}.{item['key']}: cited {cited!r} != recorded {recorded!r}")
        return problems


# --------------------------------------------------------------------------------------------- decisions
@dataclass
class Decision:
    action: str
    value: float  # final prediction (base for keep; ignored for abstain)
    tools_called: List[str]
    rationale: str = ""
    rejected: bool = False


def bounded(case: UnitCase, value: float) -> float:
    return float(np.clip(value, case.base_pred - case.residual_sd, case.base_pred + case.residual_sd))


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
        (case.base_pred - case.neighbour_pred) / case.residual_sd,
        (case.base_pred - case.pred_a) / case.residual_sd,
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

    def fit(self, cases: Sequence[UnitCase], observed: Dict[str, float]) -> "LearnedRouter":
        import lightgbm as lgb

        x, y = [], []
        names = list(CANDIDATE_CORRECTIONS)
        for case in cases:
            if case.unit_id not in observed:
                continue
            errors = [abs(fn(case) - observed[case.unit_id]) for fn in CANDIDATE_CORRECTIONS.values()]
            x.append(_router_features(case))
            y.append(int(np.argmin(errors)))
        if len(set(y)) < 2:
            self.default = names[y[0]] if y else "keep"
            return self
        self.model = lgb.LGBMClassifier(
            n_estimators=100, num_leaves=15, min_child_samples=20, random_state=self.seed, verbose=-1
        )
        self.model.fit(np.asarray(x, dtype=float), np.asarray(y))
        return self

    def decide(self, case: UnitCase) -> Decision:
        names = list(CANDIDATE_CORRECTIONS)
        if self.model is None:
            choice = self.default
        else:
            choice = names[int(self.model.predict(np.asarray([_router_features(case)], dtype=float))[0])]
        value = CANDIDATE_CORRECTIONS[choice](case)
        return Decision("keep" if choice == "keep" else "adjust", value, [], f"router chose {choice}")


SYSTEM_PROMPT = """You resolve hard cases in an urban resilience model. A learned model predicted how much activity a
500 m grid cell will lose in a rain event (excess cumulative loss, higher = worse). This cell was flagged because
{flags}. Use the diagnostic tools to decide whether the base prediction should be kept, adjusted (within
[base - sd, base + sd]) or withheld (abstain) because the evidence cannot support any prediction.

Tools: {tools}. Reply with exactly one JSON object per turn:
  {{"action": "call_tool", "tool": "<name>"}}
  {{"action": "final", "decision": "keep|adjust|abstain", "value": <number, required for adjust>,
    "evidence": [{{"call_id": "...", "key": "...", "value": <copied exactly from the tool output>}}],
    "rationale": "<one sentence>"}}
Every number you rely on must be cited from a tool output. At most {max_calls} tool calls."""


class LLMAgentPolicy:
    """ReAct-style LLM controller with anti-fabrication checks on its final decision."""

    name = "llm_agent"

    def __init__(self, client, max_calls: int = MAX_TOOL_CALLS):
        self.client = client
        self.max_calls = max_calls
        self.rejections = 0

    def decide(self, case: UnitCase) -> Decision:
        ledger = ToolLedger(case)
        messages = [
            {
                "role": "system",
                "content": SYSTEM_PROMPT.format(
                    flags=", ".join(case.flags), tools=", ".join(TOOLS), max_calls=self.max_calls
                ),
            },
            {
                "role": "user",
                "content": json.dumps(
                    {"unit_id": case.unit_id, "base_prediction": case.base_pred, "sd": case.residual_sd}
                ),
            },
        ]
        for _ in range(self.max_calls + 1):
            reply = self.client.complete_json(messages)
            messages.append({"role": "assistant", "content": json.dumps(reply)})
            if reply.get("action") == "call_tool" and len(ledger.calls) < self.max_calls and reply.get("tool") in TOOLS:
                call_id, output = ledger.call(reply["tool"])
                messages.append(
                    {"role": "user", "content": json.dumps({"call_id": call_id, "output": output}, default=float)}
                )
                continue
            if reply.get("action") == "final":
                return self._finalise(case, ledger, reply)
            break
        self.rejections += 1
        return Decision(
            "keep", case.base_pred, [c["tool"] for c in ledger.calls.values()], "no valid final decision", True
        )

    def _finalise(self, case: UnitCase, ledger: ToolLedger, reply: Dict[str, Any]) -> Decision:
        called = [c["tool"] for c in ledger.calls.values()]
        action = reply.get("decision")
        problems = ledger.verify(reply.get("evidence", []))
        if action not in ACTIONS or problems or (action != "keep" and not reply.get("evidence")):
            self.rejections += 1
            return Decision("keep", case.base_pred, called, f"rejected: {problems or 'missing evidence'}", True)
        if action == "adjust":
            value = reply.get("value")
            if not isinstance(value, (int, float)):
                self.rejections += 1
                return Decision("keep", case.base_pred, called, "rejected: adjust without value", True)
            return Decision("adjust", bounded(case, float(value)), called, reply.get("rationale", ""))
        return Decision(action, case.base_pred, called, reply.get("rationale", ""))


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
    panel: str = "expanded",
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
        train_cases = [c for e, cs in cases_by_event.items() if config.event_groups[e] != group for c in cs]
        train_obs = {
            k: v for e, o in observed_by_event.items() if config.event_groups[e] != group for k, v in o.items()
        }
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
