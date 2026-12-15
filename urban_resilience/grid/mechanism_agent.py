"""Mechanism-investigation agent (framework B, layer 4): which resilience mechanism dominated an area in an event?

Unit of analysis: an *area* (a 2 km block by default) in one event. Mechanisms:

* ``local_exposure_loss``   -- a loss beyond the citywide movement where local rain was clearly heavier;
* ``functional_sensitivity_loss`` -- a loss beyond the citywide movement *without* heavier local rain: what the area
  is used for makes its activity more sensitive (exposure versus sensitivity, in the hazard-exposure-vulnerability
  sense); land use is the supporting evidence;
* ``citywide_avoidance``    -- a loss that tracks the citywide movement (relative deficit near zero);
* ``redistribution``        -- the loss is partly absorbed by neighbouring areas' gains (redundancy);
* ``postponement``          -- activity comes back after the shock (adaptation);
* ``no_notable_effect``     -- no loss beyond ordinary-day noise;
* ``unidentifiable``        -- data or signal too weak to say (the honest answer when evidence is missing).

Tools are deterministic and read only the area's recorded evidence (targets, features, rainfall, memory of earlier
events). The fixed policy calls every tool and applies a rule tree; the LLM policy chooses tools and must cite tool
outputs exactly (``EvidenceLedger``), otherwise its conclusion is rejected and recorded as ``unidentifiable``.
Text evidence (warnings, impact reports) plugs in through ``event_context`` once those sources are registered.
``run_policy_batch`` runs a policy over many cases in parallel threads and appends one JSON line per case, so an
interrupted run resumes where it stopped; ``stratified_sample`` picks the cases for costly LLM runs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

MECHANISMS = (
    "local_exposure_loss",
    "functional_sensitivity_loss",
    "citywide_avoidance",
    "redistribution",
    "postponement",
    "no_notable_effect",
    "unidentifiable",
)
MAX_CALLS = 7


@dataclass
class AreaCase:
    """One area in one event: its recorded evidence, the event context and its earlier conclusions."""

    area_id: str
    event_id: str
    evidence: Dict[str, float]  # targets, features and exposure for this area in this event
    event_context: Dict[str, Any] = field(default_factory=dict)
    memory: List[Dict[str, Any]] = field(default_factory=list)  # earlier events' conclusions for this area


def _f(case: AreaCase, key: str) -> float:
    value = case.evidence.get(key, np.nan)
    return float(value) if value is not None else float("nan")


def tool_loss_profile(case: AreaCase) -> Dict[str, Any]:
    """Shock-period loss (onset to 6 h after the shock), absolute and beyond the citywide movement."""
    return {
        "shock_loss_share": _f(case, "shock_loss"),
        "std_excess_shock_loss": _f(case, "std_excess_shock_loss"),
        "relative_shock_loss_excess": _f(case, "excess_rel_shock_loss"),
        "relative_shock_loss_z": _f(case, "rel_shock_loss_z"),
        "city_shock_loss_share": float(case.event_context.get("city_shock_loss", np.nan)),
        "city_shock_loss_z": float(case.event_context.get("city_shock_loss_z", np.nan)),
    }


def tool_rain_exposure(case: AreaCase) -> Dict[str, Any]:
    """Local rain total against the city mean (ratio >= 1.2 counts as clearly heavier)."""
    local = _f(case, "e_rain_total_mm")
    city = float(case.event_context.get("city_rain_total_mm", np.nan))
    return {
        "local_rain_mm": local,
        "city_mean_rain_mm": city,
        "local_vs_city_ratio": local / city if city and np.isfinite(city) and city > 0 else float("nan"),
    }


def tool_redistribution(case: AreaCase) -> Dict[str, Any]:
    """Net beyond-city gain of the neighbours during the shock (``response.four_r_metrics``)."""
    return {
        "neighbour_absorption": _f(case, "neighbour_absorption"),
        "neighbour_gain": _f(case, "neighbour_gain"),
        "neighbour_gain_z": _f(case, "neighbour_gain_z"),
    }


def tool_postponement(case: AreaCase) -> Dict[str, Any]:
    """Net beyond-city gain of the area in the 24 h after the shock (``response.four_r_metrics``)."""
    return {
        "rebound_ratio": _f(case, "rebound_ratio"),
        "rebound_gain": _f(case, "rebound_gain"),
        "rebound_gain_z": _f(case, "rebound_gain_z"),
    }


# E1 (descriptive): metrics whose event-level identifiability is reported; not used to gate mechanism conclusions,
# because the semi-synthetic test showed the share-of-z>2 rule removes most real signal (common day-level swings).
IDENTIFIABILITY_METRICS = (
    "shock_loss",
    "cumulative_loss",
    "rel_shock_loss",
    "rel_cumulative_loss",
    "rebound_gain",
    "neighbour_gain",
)


def tool_data_quality(case: AreaCase) -> Dict[str, Any]:
    """Whether the area's labels are supported and how many placebo windows back them."""
    return {
        "identifiable": bool(case.evidence.get("identifiable", False)),
        "supported_share": _f(case, "supported_share"),
        "expected_mean": _f(case, "expected_mean"),
        "placebos": float(case.event_context.get("placebos", np.nan)),
    }


def event_identifiability(summary: Dict[str, Any]) -> Dict[str, bool]:
    """E1 rule on a panel's saved placebo summary: event share of z > 2 above the placebo 95th percentile."""
    placebo = summary.get("placebo") or {}
    flags = {}
    for m in IDENTIFIABILITY_METRICS:
        event, null = placebo.get(f"{m}_share_z2_event"), placebo.get(f"{m}_share_z2_placebo")
        if event is not None and null:
            flags[m] = bool(event > float(np.nanpercentile(null, 95)))
    return flags


def tool_land_use(case: AreaCase) -> Dict[str, Any]:
    """EULUC-China land-use shares and mix of the area."""
    keys = (
        "b_euluc_residential_share",
        "b_euluc_commercial_share",
        "b_euluc_industrial_share",
        "b_euluc_public_share",
        "b_euluc_green_share",
        "b_euluc_mix_entropy",
    )
    return {k.replace("b_euluc_", ""): _f(case, k) for k in keys}


def tool_event_context(case: AreaCase) -> Dict[str, Any]:
    """Event-level context, including warning texts and impact records once connected."""
    ctx = {k: v for k, v in case.event_context.items() if k != "placebos"}
    ctx.setdefault("warning_text", "unavailable (warning ledger not registered yet)")
    return ctx


def tool_memory(case: AreaCase) -> Dict[str, Any]:
    """This area's conclusions in earlier events."""
    if not case.memory:
        return {"previous_events": 0, "previous_mechanisms": "none"}
    return {
        "previous_events": len(case.memory),
        "previous_mechanisms": ", ".join(f"{m['event_id']}:{m['mechanism']}" for m in case.memory),
    }


TOOLS: Dict[str, Callable[[AreaCase], Dict[str, Any]]] = {
    "data_quality": tool_data_quality,
    "loss_profile": tool_loss_profile,
    "rain_exposure": tool_rain_exposure,
    "redistribution": tool_redistribution,
    "postponement": tool_postponement,
    "land_use": tool_land_use,
    "event_context": tool_event_context,
    "memory": tool_memory,
}
FIXED_ORDER = tuple(TOOLS)


class EvidenceLedger:
    """Records every tool call so that a policy's cited evidence can be checked exactly."""

    def __init__(self, case: AreaCase, tools: Optional[Dict[str, Callable[[AreaCase], Dict[str, Any]]]] = None):
        self.case = case
        self.tools = tools or TOOLS
        self.calls: Dict[str, Dict[str, Any]] = {}

    def call(self, tool: str) -> tuple[str, Dict[str, Any]]:
        call_id = f"call_{len(self.calls) + 1}_{tool}"
        output = self.tools[tool](self.case)
        self.calls[call_id] = {"tool": tool, "output": output}
        return call_id, output

    def output(self, tool: str) -> Optional[Dict[str, Any]]:
        return next((c["output"] for c in self.calls.values() if c["tool"] == tool), None)

    def verify(self, evidence: Sequence[Dict[str, Any]]) -> List[str]:
        from urban_resilience.application import StrictEvidenceAuditor
        from urban_resilience.domain import EvidenceCitation, ToolRecord

        history = [ToolRecord(cid, c["tool"], c["output"]) for cid, c in self.calls.items()]
        citations = [
            EvidenceCitation(str(item.get("call_id", "")), str(item.get("key", "")), item.get("value"))
            for item in evidence
        ]
        return StrictEvidenceAuditor().verify_citations(citations, history)


@dataclass
class Diagnosis:
    """A policy's conclusion for one area: mechanism, confidence, tools used and rationale.

    LLM policies also keep their trace (pre-registration addendum 12, recording only): the evidence they cited, the
    citation checks that failed, why an answer was rejected, every tool call with its output, and the exchange.
    """

    area_id: str
    mechanism: str
    confidence: str  # high | medium | low
    tools_called: List[str]
    rationale: str = ""
    rejected: bool = False
    evidence: List[Dict[str, Any]] = field(default_factory=list)
    problems: List[str] = field(default_factory=list)
    rejection: Optional[str] = None  # no_valid_final | unknown_mechanism | citation_mismatch | missing_evidence
    calls: List[Dict[str, Any]] = field(default_factory=list)
    transcript: Optional[List[Dict[str, str]]] = None


# thresholds of the fixed rule tree (documented, not tuned on outcomes)
EXPOSURE_RATIO = 1.2  # local rain at least 20% above the city mean
ABSORB = 0.5  # neighbours' gains cover at least half of the loss ...
REBOUND = 0.5  # ... or at least half of the loss comes back afterwards ...
UNUSUAL_Z = 2.0  # placebo z beyond which a loss or gain is unusual (citywide, beyond-city, rebound, neighbours)
CITY_LOSS = 0.02  # ... and a citywide loss must also be at least 2% of expected activity (an effect size, as above)


def rule_diagnosis(case: AreaCase, ledger: EvidenceLedger) -> Diagnosis:
    """The fixed rule tree, applied to whatever tool outputs the ledger holds."""
    tools = [c["tool"] for c in ledger.calls.values()]
    q = ledger.output("data_quality")
    if q is not None and (not q["identifiable"] or not (q["placebos"] >= 3)):
        return Diagnosis(case.area_id, "unidentifiable", "high", tools, "insufficient support or placebos")
    loss = ledger.output("loss_profile")
    if loss is None:
        return Diagnosis(case.area_id, "unidentifiable", "low", tools, "loss profile not examined")
    redistribution, postponement = ledger.output("redistribution"), ledger.output("postponement")
    if (
        redistribution
        and redistribution["neighbour_absorption"] >= ABSORB
        and redistribution["neighbour_gain_z"] >= UNUSUAL_Z
    ):
        return Diagnosis(case.area_id, "redistribution", "medium", tools, "neighbours absorbed most of the loss")
    if postponement and postponement["rebound_ratio"] >= REBOUND and postponement["rebound_gain_z"] >= UNUSUAL_Z:
        return Diagnosis(case.area_id, "postponement", "medium", tools, "activity came back after the shock")
    relative, relative_z = loss["relative_shock_loss_excess"], loss["relative_shock_loss_z"]
    if not (np.isfinite(relative) and np.isfinite(relative_z)):
        return Diagnosis(case.area_id, "unidentifiable", "low", tools, "loss relative to the city unknown")
    if relative <= 0 or relative_z < UNUSUAL_Z:
        city, city_share = loss["city_shock_loss_z"], loss["city_shock_loss_share"]
        if not (np.isfinite(city) and np.isfinite(city_share)):
            return Diagnosis(case.area_id, "unidentifiable", "low", tools, "citywide loss unknown")
        if city >= UNUSUAL_Z and city_share >= CITY_LOSS:
            return Diagnosis(
                case.area_id,
                "citywide_avoidance",
                "medium",
                tools,
                f"citywide loss (city z={city:.2f}), not beyond it here (relative z={relative_z:.2f})",
            )
        return Diagnosis(
            case.area_id,
            "no_notable_effect",
            "medium",
            tools,
            f"no citywide loss (city z={city:.2f}) and none beyond it (relative z={relative_z:.2f})",
        )
    rain = ledger.output("rain_exposure")
    ratio = rain["local_vs_city_ratio"] if rain else float("nan")
    if not np.isfinite(ratio):
        return Diagnosis(case.area_id, "unidentifiable", "low", tools, "loss beyond city, local rain not known")
    if ratio >= EXPOSURE_RATIO:
        return Diagnosis(
            case.area_id,
            "local_exposure_loss",
            "medium",
            tools,
            f"loss beyond city with local rain {ratio:.2f}x the city mean",
        )
    # loss beyond the city without heavier rain: sensitivity, not exposure; land use is the supporting evidence
    confidence = "medium" if ledger.output("land_use") is not None else "low"
    return Diagnosis(
        case.area_id,
        "functional_sensitivity_loss",
        confidence,
        tools,
        f"loss beyond city although local rain is {ratio:.2f}x the city mean",
    )


class FixedMechanismPolicy:
    """Calls every tool in a fixed order and applies the rule tree."""

    name = "fixed_order"

    def diagnose(self, case: AreaCase) -> Diagnosis:
        ledger = EvidenceLedger(case)
        for tool in FIXED_ORDER:
            ledger.call(tool)
        return rule_diagnosis(case, ledger)


class RandomMechanismPolicy:
    """Calls a seeded random subset of tools and applies the rule tree."""

    name = "random_order"

    def __init__(self, seed: int = 0, calls: int = 4):
        self.rng = np.random.default_rng(seed)
        self.calls = calls

    def diagnose(self, case: AreaCase) -> Diagnosis:
        ledger = EvidenceLedger(case)
        for tool in self.rng.permutation(list(TOOLS))[: self.calls]:
            ledger.call(str(tool))
        return rule_diagnosis(case, ledger)


def tool_features(case: AreaCase) -> Dict[str, float]:
    """Every tool's numeric output for one case, flattened as ``<tool>.<key>`` (booleans as 0/1, text dropped)."""
    out: Dict[str, float] = {}
    for tool, fn in TOOLS.items():
        for key, value in fn(case).items():
            if isinstance(value, (bool, np.bool_)):
                out[f"{tool}.{key}"] = float(value)
            elif isinstance(value, (int, float, np.number)):
                out[f"{tool}.{key}"] = float(value)
    return out


LEARNED_PARAMS = dict(
    n_estimators=300,
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=50,
    colsample_bytree=0.8,
    subsample=0.8,
    subsample_freq=1,
    random_state=42,
    verbose=-1,
)


class LearnedMechanismPolicy:
    """Supervised non-LLM comparator: a LightGBM classifier over every tool's output (the fixed policy's evidence),
    trained on labelled pseudo-events (``urban_resilience.grid.injection``) of other events. Fixed parameters."""

    name = "learned_classifier"

    def __init__(self, model, feature_names: Sequence[str]):
        self.model = model
        self.feature_names = list(feature_names)

    @classmethod
    def fit(cls, features: pd.DataFrame, labels: Sequence[str]) -> "LearnedMechanismPolicy":
        import lightgbm as lgb

        model = lgb.LGBMClassifier(**LEARNED_PARAMS, n_jobs=4)
        model.fit(features.astype(float), np.asarray(labels))
        return cls(model, features.columns)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.model.predict(features.reindex(columns=self.feature_names).astype(float))

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        proba = self.model.predict_proba(features.reindex(columns=self.feature_names).astype(float))
        return pd.DataFrame(proba, columns=[str(c) for c in self.model.classes_], index=features.index)

    def as_tool(self) -> Callable[[AreaCase], Dict[str, Any]]:
        """``learned_estimate`` tool for the LLM agent: the classifier's top two mechanisms and probabilities."""

        def learned_estimate(case: AreaCase) -> Dict[str, Any]:
            proba = self.predict_proba(pd.DataFrame([tool_features(case)])).iloc[0].sort_values(ascending=False)
            return {
                "predicted_mechanism": str(proba.index[0]),
                "probability": round(float(proba.iloc[0]), 3),
                "second_mechanism": str(proba.index[1]),
                "second_probability": round(float(proba.iloc[1]), 3),
            }

        return learned_estimate

    def diagnose(self, case: AreaCase) -> Diagnosis:
        row = pd.DataFrame([tool_features(case)])
        mechanism = str(self.predict(row)[0])
        return Diagnosis(case.area_id, mechanism, "medium", list(TOOLS), "learned classifier")


SYSTEM_PROMPT = """You investigate urban resilience to rainstorms. For one area (a 1 km grid cell in Beijing) in
one rain event, decide which mechanism dominated the change in people's inflow, compared with ordinary days at the
same clock time (placebo windows).

Mechanisms and their reference conditions. Loss and gain measures are net sums, beyond the citywide movement where
named "relative" or "gain"; z values compare the event with the same area (or, for city_shock_loss_z, the whole city)
on ordinary days. "Beyond the citywide movement" means relative_shock_loss_excess > 0 and relative_shock_loss_z >=
{unusual_z}; a "citywide loss" means city_shock_loss_z >= {unusual_z} and city_shock_loss_share >= {city_loss}.
- redistribution: neighbour_absorption >= {absorb} and neighbour_gain_z >= {unusual_z}.
- postponement: rebound_ratio >= {rebound} and rebound_gain_z >= {unusual_z}.
- local_exposure_loss: loss beyond the citywide movement, and local_vs_city_ratio >= {exposure}.
- functional_sensitivity_loss: loss beyond the citywide movement although local_vs_city_ratio < {exposure}: the
  area's function (land use) makes its activity more sensitive to rain.
- citywide_avoidance: a citywide loss, and the area's loss is not beyond it.
- no_notable_effect: no citywide loss and no loss beyond it.
- unidentifiable: identifiable is false, fewer than 3 placebos, or the evidence a conclusion needs is null.
Redistribution and postponement take precedence over the other mechanisms when their conditions hold. The ratios
(neighbour_absorption, rebound_ratio) are effect sizes and noisy on their own; the gain z values say whether the gain
is unusual. Day-to-day citywide swings are large, so an area's own standardised loss (std_excess_shock_loss) is
context, not a criterion.
{tool_notes}
How to investigate:
1. Call data_quality first; if it fails, answer unidentifiable.
2. Call loss_profile. Then call only the tools that can change your answer (redistribution, postponement,
   rain_exposure).
{conflict_step}{last_step}. Never call a tool twice. Prefer unidentifiable over guessing.

Tools: {tools}. Reply with exactly one JSON object per turn:
  {{"action": "call_tool", "tool": "<name>"}}
  {{"action": "final", "mechanism": "<one of the mechanisms>", "confidence": "high|medium|low",
    "evidence": [{{"call_id": "...", "key": "...", "value": <copied exactly>}}], "rationale": "<one sentence>"}}
Every number you rely on must be cited from a tool output. At most {max_calls} tool calls."""


def _jsonable(output: Dict[str, Any]) -> Dict[str, Any]:
    """Tool output as sent to the LLM: NaN becomes null (``EvidenceLedger.verify`` accepts a cited null for NaN)."""
    return {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in output.items()}


LEARNED_NOTE = """learned_estimate: a classifier trained on cases with known mechanisms (ordinary days with injected
effects). It is usually right on typical cases; check it against the evidence when its probability is low or the
evidence conflicts, and say why when you depart from it."""


CONFLICT_STEP = """3. When evidence conflicts or sits near a reference value (e.g. a loss beyond the city with light local rain, or a
   large rebound that ordinary days also show), gather what resolves it: land_use for the area's function, memory
   for how this area behaved in earlier events, event_context for warnings. Lower your confidence when it remains.
"""


def system_prompt(
    max_calls: int = MAX_CALLS, tools: Optional[Sequence[str]] = None, tool_notes: str = "", conflict_step: bool = True
) -> str:
    """The agent's instructions; ``conflict_step=False`` drops the conflict-resolution step (ablation E4)."""
    return SYSTEM_PROMPT.format(
        absorb=ABSORB,
        rebound=REBOUND,
        unusual_z=UNUSUAL_Z,
        exposure=EXPOSURE_RATIO,
        city_loss=CITY_LOSS,
        tools=", ".join(tools or TOOLS),
        max_calls=max_calls,
        tool_notes=tool_notes,
        conflict_step=CONFLICT_STEP if conflict_step else "",
        last_step=4 if conflict_step else 3,
    )


class LLMMechanismPolicy:
    """LLM agent that chooses tools and must cite their outputs; uncited or invented evidence is rejected.

    Orchestrated by the three-layer harness (``domain.ToolRegistry`` + ``application.AgentLoop`` +
    ``adapters.JsonLLMModelAdapter``), with optional ``subagents`` delegation.
    """

    name = "llm_agent"

    def __init__(
        self,
        client,
        max_calls: int = MAX_CALLS,
        extra_tools: Optional[Dict[str, Callable[[AreaCase], Dict[str, Any]]]] = None,
        tool_notes: str = "",
        drop_tools: Sequence[str] = (),
        conflict_step: bool = True,
        subagents: Optional[Sequence[Any]] = None,
    ):
        self.client = client
        self.max_calls = max_calls
        self.tools = {k: v for k, v in {**TOOLS, **(extra_tools or {})}.items() if k not in set(drop_tools)}
        self.tool_notes = tool_notes
        self.conflict_step = conflict_step
        self.subagents = list(subagents or ())
        self.rejections = 0
        parts = (
            list(extra_tools or {}) + [f"no_{t}" for t in drop_tools] + ([] if conflict_step else ["no_conflict_step"])
        )
        if parts:
            self.name = "llm_agent_" + "_".join(parts)

    def diagnose(self, case: AreaCase) -> Diagnosis:
        from urban_resilience.adapters import JsonLLMModelAdapter, area_case_to_context
        from urban_resilience.application import AgentLoop, LoopConfig
        from urban_resilience.domain import ToolRegistry

        registry = ToolRegistry()
        for name, fn in self.tools.items():
            registry.register_fn(name, lambda _ctx, _fn=fn: _fn(case))
        tool_names = list(self.tools) + [s.name for s in self.subagents]
        loop = AgentLoop(
            model=JsonLLMModelAdapter(self.client, decision_field="mechanism"),
            tools=registry,
            config=LoopConfig(
                max_tool_calls=self.max_calls,
                valid_decisions=MECHANISMS,
                fallback_decision="unidentifiable",
                decisions_exempt_from_evidence={"unidentifiable"},
                unknown_decision_reason="unknown_mechanism",
            ),
            subagents=self.subagents,
        )
        res = loop.run(
            context=area_case_to_context(case),
            system_prompt=system_prompt(self.max_calls, tool_names, self.tool_notes, self.conflict_step),
            initial_user_message=json.dumps({"area_id": case.area_id, "event_id": case.event_id}),
        )
        if res.rejected:
            self.rejections += 1
        cited = (
            [{"call_id": c.call_id, "key": c.key, "value": c.value} for c in res.final_response.citations]
            if res.final_response is not None
            else []
        )
        return Diagnosis(
            area_id=case.area_id,
            mechanism=res.decision,
            confidence=res.confidence,
            tools_called=[r.tool_name for r in res.tool_records],
            rationale=res.rationale,
            rejected=res.rejected,
            evidence=cited,
            problems=list(res.problems),
            rejection=res.rejection_reason,
            calls=[{"call_id": r.call_id, "tool": r.tool_name, "output": _jsonable(r.output)} for r in res.tool_records],
            transcript=[{"role": m.role, "content": m.content} for m in res.conversation.messages],
        )


def finalise_reply(case: AreaCase, ledger: EvidenceLedger, reply: Dict[str, Any]) -> Diagnosis:
    """Checks a final LLM answer against the ledger: unknown mechanisms, citations that do not match a recorded tool
    output, and conclusions without evidence are rejected (recorded as ``unidentifiable``)."""
    tools = [c["tool"] for c in ledger.calls.values()]
    mechanism, evidence = reply.get("mechanism"), reply.get("evidence", [])
    problems = ledger.verify(evidence)
    needs_evidence = mechanism not in ("unidentifiable",)
    cited = list(evidence) if isinstance(evidence, list) else []
    if mechanism not in MECHANISMS:
        rejection: Optional[str] = "unknown_mechanism"
    elif problems:
        rejection = "citation_mismatch"
    elif needs_evidence and not evidence:
        rejection = "missing_evidence"
    else:
        rejection = None
    if rejection:
        return Diagnosis(
            case.area_id,
            "unidentifiable",
            "low",
            tools,
            f"rejected: {problems or 'missing evidence or unknown mechanism'}",
            True,
            evidence=cited,
            problems=problems,
            rejection=rejection,
        )
    confidence = reply.get("confidence") if reply.get("confidence") in ("high", "medium", "low") else "low"
    return Diagnosis(case.area_id, mechanism, confidence, tools, reply.get("rationale", ""), evidence=cited)


def no_valid_final(case: AreaCase, ledger: EvidenceLedger) -> Diagnosis:
    """The answer recorded when the LLM gives no valid final reply within its budget."""
    return Diagnosis(
        case.area_id,
        "unidentifiable",
        "low",
        [c["tool"] for c in ledger.calls.values()],
        "no valid final answer",
        True,
        rejection="no_valid_final",
    )


def ledger_records(ledger: EvidenceLedger) -> List[Dict[str, Any]]:
    """Every tool call of a ledger with its output as sent to the LLM (NaN as null), in call order."""
    return [{"call_id": cid, "tool": c["tool"], "output": _jsonable(c["output"])} for cid, c in ledger.calls.items()]


def attach_trace(d: Diagnosis, ledger: EvidenceLedger, messages: List[Dict[str, str]]) -> Diagnosis:
    """Adds the tool calls and the full exchange to a diagnosis (recording only; the conclusion is unchanged)."""
    d.calls = ledger_records(ledger)
    d.transcript = list(messages)
    return d


SINGLE_SHOT_STEPS = """How to decide: every tool has already been called for you and its output is in the user message
(tool_outputs). Read them and reply with exactly one JSON object:
  {"action": "final", "mechanism": "<one of the mechanisms>", "confidence": "high|medium|low",
    "evidence": [{"call_id": "...", "key": "...", "value": <copied exactly>}], "rationale": "<one sentence>"}
Every number you rely on must be cited from a tool output. Prefer unidentifiable over guessing."""


def single_shot_prompt(tools: Optional[Sequence[str]] = None, tool_notes: str = "") -> str:
    """The agent's instructions up to its investigation steps (mechanisms, reference conditions and tool notes are the
    same text), followed by a one-reply instruction instead of the tool-calling loop."""
    head = system_prompt(MAX_CALLS, tools, tool_notes).split("How to investigate:")[0]
    return head + SINGLE_SHOT_STEPS


class SingleShotMechanismPolicy:
    """Exploratory baseline (pre-registration addendum 12): the same tools, all called up front, one LLM reply, the same
    citation check. It answers whether choosing tools step by step adds anything over reading every output at once."""

    name = "llm_single_shot"

    def __init__(
        self,
        client,
        extra_tools: Optional[Dict[str, Callable[[AreaCase], Dict[str, Any]]]] = None,
        tool_notes: str = "",
    ):
        self.client = client
        self.tools = {**TOOLS, **(extra_tools or {})}
        self.tool_notes = tool_notes
        self.rejections = 0
        if extra_tools:
            self.name = "llm_single_shot_" + "_".join(extra_tools)

    def diagnose(self, case: AreaCase) -> Diagnosis:
        from urban_resilience.adapters import JsonLLMModelAdapter, area_case_to_context
        from urban_resilience.application import StrictEvidenceAuditor
        from urban_resilience.domain import Conversation, ToolRecord

        ledger = EvidenceLedger(case, self.tools)
        for tool in self.tools:
            ledger.call(tool)
        history = [ToolRecord(cid, c["tool"], c["output"]) for cid, c in ledger.calls.items()]
        payload = {"area_id": case.area_id, "event_id": case.event_id, "tool_outputs": ledger_records(ledger)}
        conv = Conversation(session_id=f"{case.event_id}:{case.area_id}:single_shot")
        conv.append("system", single_shot_prompt(list(self.tools), self.tool_notes))
        conv.append("user", json.dumps(payload, default=float))
        adapter = JsonLLMModelAdapter(self.client, decision_field="mechanism")
        step = adapter.next_step(conv, area_case_to_context(case))
        conv.append("assistant", json.dumps(step.raw, ensure_ascii=False, default=float))
        transcript = [{"role": m.role, "content": m.content} for m in conv.messages]
        calls = ledger_records(ledger)
        tools = [r.tool_name for r in history]
        if step.kind != "final" or step.final_response is None:
            self.rejections += 1
            reason = "citation_mismatch" if step.error == "malformed evidence field" else "no_valid_final"
            return Diagnosis(
                case.area_id,
                "unidentifiable",
                "low",
                tools,
                step.error or "no valid final answer",
                True,
                problems=[step.error] if step.error else [],
                rejection=reason,
                calls=calls,
                transcript=transcript,
            )
        final = step.final_response
        cited = [{"call_id": c.call_id, "key": c.key, "value": c.value} for c in final.citations]
        problems = StrictEvidenceAuditor().verify_citations(final.citations, history)
        if final.decision not in MECHANISMS:
            rejection: Optional[str] = "unknown_mechanism"
        elif problems:
            rejection = "citation_mismatch"
        elif final.decision != "unidentifiable" and not final.citations:
            rejection = "missing_evidence"
        else:
            rejection = None
        if rejection:
            self.rejections += 1
            return Diagnosis(
                case.area_id,
                "unidentifiable",
                "low",
                tools,
                f"rejected: {problems or rejection}",
                True,
                evidence=cited,
                problems=problems,
                rejection=rejection,
                calls=calls,
                transcript=transcript,
            )
        return Diagnosis(
            case.area_id,
            final.decision,
            final.confidence,
            tools,
            final.rationale,
            evidence=cited,
            calls=calls,
            transcript=transcript,
        )


def build_area_cases(
    event_id: str,
    panel: str = "1000m",
    memory: Optional[Dict[str, List[Dict[str, Any]]]] = None,
    city_rain_total_mm: Optional[float] = None,
    text=None,
    include_impacts: bool = True,
) -> List[AreaCase]:
    """Area cases for one event from saved targets and features (retrospective diagnosis).

    ``text`` (a ``text_evidence.TextEvidence``) adds, per area, the warnings issued before the onset for its district
    and -- with ``include_impacts`` -- the impact records matched to it, as ``event_context`` fields.
    """
    from urban_resilience.grid.targets import TARGETS_DIR

    targets = pd.read_csv(TARGETS_DIR / event_id / panel / "units.csv", index_col="unit_id", dtype={"unit_id": str})
    from urban_resilience.config import ProjectPaths

    feature_path = ProjectPaths.OUTPUTS_DIR / "grid" / "features" / event_id / panel / "features.csv"
    features = (
        pd.read_csv(feature_path, index_col="unit_id", dtype={"unit_id": str}) if feature_path.is_file() else None
    )
    table = targets.join(features, rsuffix="_f") if features is not None else targets
    summary = json.loads((TARGETS_DIR / event_id / panel / "summary.json").read_text(encoding="utf-8"))
    placebos = len((summary.get("placebo") or {}).get("placebo_onsets", []))
    city_rain = (
        city_rain_total_mm
        if city_rain_total_mm is not None
        else float(table.get("e_rain_total_mm", pd.Series(dtype=float)).mean())
    )
    placebo_summary = summary.get("placebo") or {}
    context = {
        "event_id": event_id,
        "city_rain_total_mm": city_rain,
        "placebos": placebos,
        "city_shock_loss": float(placebo_summary.get("city_shock_loss", np.nan)),
        "city_shock_loss_z": float(placebo_summary.get("city_shock_loss_z", np.nan)),
        "weekend": float(table["e_weekend"].iloc[0]) if "e_weekend" in table else float("nan"),
    }
    area_text: Dict[str, Dict[str, Any]] = {}
    if text is not None and text.connected:
        from urban_resilience.grid.build import load_panel
        from urban_resilience.grid.targets import load_grid_events

        spec = next(e for e in load_grid_events(eligible_only=False) if e.event_id == event_id)
        cells = load_panel(int(panel[:-1])).cells if panel.endswith("m") and panel[:-1].isdigit() else table
        window_end = spec.shock_end + pd.Timedelta(hours=spec.horizon_hours)
        area_text = text.contexts(
            spec.onset, window_end, cells.loc[cells.index.intersection(table.index)], include_impacts
        )
    cases = []
    for area_id, row in table.iterrows():
        evidence = {
            k: (bool(v) if isinstance(v, (bool, np.bool_)) else v)
            for k, v in row.items()
            if isinstance(v, (int, float, np.number, bool, np.bool_))
        }
        area_context = {**context, **area_text.get(str(area_id), {})} if area_text else context
        cases.append(
            AreaCase(str(area_id), event_id, evidence, area_context, list((memory or {}).get(str(area_id), [])))
        )
    return cases


def diagnose_events(event_ids: Sequence[str], policy, panel: str = "2000m") -> pd.DataFrame:
    """Runs a policy over events in time order, feeding each area's earlier conclusions back as memory."""
    memory: Dict[str, List[Dict[str, Any]]] = {}
    rows = []
    for event_id in event_ids:
        for case in build_area_cases(event_id, panel, memory):
            d = policy.diagnose(case)
            rows.append(
                {
                    "event_id": event_id,
                    "area_id": d.area_id,
                    "mechanism": d.mechanism,
                    "confidence": d.confidence,
                    "tools": len(d.tools_called),
                    "rejected": d.rejected,
                }
            )
            memory.setdefault(d.area_id, []).append({"event_id": event_id, "mechanism": d.mechanism})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------------------------------------------
# batch runs: parallel within an event, events in time order, resumable from an append-only JSON-lines file
# ---------------------------------------------------------------------------------------------------------------

def _redact(text: str) -> str:
    """Provider errors can echo (masked) keys; never write them to the run file."""
    from urban_resilience.adapters import redact_secrets

    return redact_secrets(text)


def transcript_path(out_path: Path) -> Path:
    """Where a batch run keeps the LLM exchanges: ``<run>.transcripts.jsonl`` next to ``<run>.jsonl``."""
    from urban_resilience.adapters import JsonlSessionStore

    return JsonlSessionStore(out_path, subject_key="area_id").trace_path


def load_batch_records(path: Path) -> Dict[tuple, Dict[str, Any]]:
    """Latest record per (event_id, area_id); a later successful retry replaces an earlier error."""
    from urban_resilience.adapters import JsonlSessionStore

    return JsonlSessionStore(path, subject_key="area_id").load_records()


def run_policy_batch(
    event_ids: Sequence[str],
    make_policy: Callable[[], Any],
    out_path: Path,
    panel: str = "2000m",
    workers: int = 8,
    areas: Optional[Dict[str, Iterable[str]]] = None,
    case_source: Optional[Callable[[str, Dict[str, List[Dict[str, Any]]]], List[AreaCase]]] = None,
) -> pd.DataFrame:
    """Runs a policy over events in time order, areas in parallel threads within an event.

    Backed by ``application.BatchRunner`` and ``adapters.JsonlSessionStore`` for resumable persistence and redaction.
    """
    from urban_resilience.adapters import JsonlSessionStore
    from urban_resilience.application import BatchRunner

    store = JsonlSessionStore(out_path, subject_key="area_id")
    source = case_source or (lambda event_id, memory: build_area_cases(event_id, panel, memory))
    event_list = list(event_ids)

    def counters(policy) -> tuple[Dict[str, int], Dict[str, int]]:
        client = getattr(policy, "client", None)
        usage, served = getattr(client, "token_usage", None), getattr(client, "served_models", None)
        return (dict(usage) if isinstance(usage, dict) else {}), (dict(served) if isinstance(served, dict) else {})

    def items_for_event(event_id: str, records: Dict[tuple, Dict[str, Any]]):
        idx = event_list.index(event_id)
        memory: Dict[str, List[Dict[str, Any]]] = {}
        for previous in event_list[:idx]:
            for (e, a), rec in records.items():
                if e == previous and rec["error"] is None:
                    memory.setdefault(a, []).append({"event_id": e, "mechanism": rec["mechanism"]})
        wanted = None if areas is None else {str(a) for a in areas.get(event_id, ())}
        return [(c.area_id, c) for c in source(event_id, memory) if wanted is None or c.area_id in wanted]

    def execute_item(policy: Any, _event_id: str, case: AreaCase):
        before, served_before = counters(policy)
        started = time.perf_counter()
        try:
            d, error = policy.diagnose(case), None
        except Exception as exc:  # recorded and retried on the next run
            d, error = None, _redact(f"{type(exc).__name__}: {exc}")[:500]
        after, served_after = counters(policy)
        rec = {
            "event_id": case.event_id,
            "area_id": case.area_id,
            "policy": getattr(policy, "name", "policy"),
            "mechanism": d.mechanism if d else None,
            "confidence": d.confidence if d else None,
            "tools": list(d.tools_called) if d else [],
            "n_tools": len(d.tools_called) if d else 0,
            "rejected": bool(d.rejected) if d else None,
            "rationale": _redact(d.rationale) if d else "",
            "tokens": {k: after[k] - before.get(k, 0) for k in after},
            "seconds": round(time.perf_counter() - started, 3),
            "error": error,
            # trace (addendum 12, recording only): cited evidence, failed checks, rejection type, tool outputs
            "evidence": d.evidence if d else [],
            "problems": [_redact(p) for p in d.problems] if d else [],
            "rejection": d.rejection if d else None,
            "calls": d.calls if d else [],
            "served_models": {
                k: v - served_before.get(k, 0) for k, v in served_after.items() if v != served_before.get(k, 0)
            },
        }
        trace = (
            {"event_id": case.event_id, "area_id": case.area_id, "messages": d.transcript}
            if d is not None and d.transcript is not None
            else None
        )
        return rec, None, trace

    records = BatchRunner(store, workers=workers).run_events(event_list, make_policy, items_for_event, execute_item)
    rows = [rec for (e, _), rec in records.items() if e in set(event_list)]
    return pd.DataFrame(rows)


def stratified_sample(
    reference: pd.DataFrame, per_stratum: int, seed: int = 0, by: Sequence[str] = ("event_id", "mechanism")
) -> pd.DataFrame:
    """Up to ``per_stratum`` cases per stratum of a reference run (by default event x fixed-policy mechanism).

    Rare mechanisms are covered at a fraction of the cost of a full run; ``weight`` (stratum size / cases taken) lets
    agreement and mechanism shares be estimated for the whole event.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for key, group in reference.groupby(list(by), sort=True):
        take = min(per_stratum, len(group))
        chosen = group.iloc[np.sort(rng.choice(len(group), size=take, replace=False))][["event_id", "area_id"]].copy()
        chosen["stratum"] = "|".join(map(str, key if isinstance(key, tuple) else (key,)))
        chosen["weight"] = len(group) / take
        parts.append(chosen)
    return (
        pd.concat(parts, ignore_index=True)
        if parts
        else pd.DataFrame(columns=["event_id", "area_id", "stratum", "weight"])
    )


def sample_areas(sample: pd.DataFrame) -> Dict[str, List[str]]:
    """Area ids per event of a stratified sample, for ``run_policy_batch(areas=...)``."""
    return {e: [str(a) for a in g["area_id"]] for e, g in sample.groupby("event_id")}


def summarise_batch(records: pd.DataFrame) -> Dict[str, Any]:
    """Counts, tool use, rejections, errors and token totals of a batch run."""
    if records.empty:
        return {"cases": 0}
    ok = records[records["error"].isna()]
    tokens = pd.DataFrame(list(ok["tokens"])) if len(ok) else pd.DataFrame()
    out = {
        "cases": int(len(records)),
        "errors": int(records["error"].notna().sum()),
        "rejected": int(ok["rejected"].fillna(False).astype(bool).sum()),
        "mean_tools": float(ok["n_tools"].mean()) if len(ok) else float("nan"),
        "mechanisms": {str(k): int(v) for k, v in ok["mechanism"].value_counts().items()},
        "tokens": {str(k): int(v) for k, v in tokens.sum().items()} if not tokens.empty else {},
        "seconds": float(ok["seconds"].sum()) if len(ok) else 0.0,
    }
    if "tools" in ok and len(ok):
        dup_counts = ok["tools"].map(lambda t: len(t) - len(set(t)) if isinstance(t, list) else 0)
        out["duplicate_tool_calls"] = int(dup_counts.sum())
        out["cases_with_duplicate_tools"] = int((dup_counts > 0).sum())
    if "rejection" in ok and len(ok):  # trace fields (addendum 12); absent in runs recorded before them
        out["rejections_by_type"] = {str(k): int(v) for k, v in ok["rejection"].dropna().value_counts().items()}
        cited = ok["evidence"].map(lambda e: len(e) if isinstance(e, list) else 0)
        out["mean_citations"] = float(cited.mean())
        served: Dict[str, int] = {}
        for item in ok.get("served_models", pd.Series(dtype=object)):
            for k, v in (item or {}).items():
                served[k] = served.get(k, 0) + int(v)
        out["served_models"] = served
    return out
