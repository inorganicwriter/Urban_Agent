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

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import re
import threading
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
        problems = []
        for item in evidence:
            call = self.calls.get(item.get("call_id"))
            if call is None or item.get("key") not in call["output"]:
                problems.append(f"unknown evidence {item.get('call_id')}.{item.get('key')}")
                continue
            recorded, cited = call["output"][item["key"]], item.get("value")
            if isinstance(recorded, float) and math.isnan(recorded):
                same = cited is None or (isinstance(cited, float) and math.isnan(cited))
            elif isinstance(recorded, float):
                same = (
                    isinstance(cited, (int, float))
                    and not isinstance(cited, bool)
                    and (abs(cited - recorded) <= 1e-6 * max(1.0, abs(recorded)))
                )
            else:
                same = cited == recorded
            if not same:
                problems.append(f"{item['call_id']}.{item['key']}: cited {cited!r} != recorded {recorded!r}")
        return problems


@dataclass
class Diagnosis:
    """A policy's conclusion for one area: mechanism, confidence, tools used and rationale."""

    area_id: str
    mechanism: str
    confidence: str  # high | medium | low
    tools_called: List[str]
    rationale: str = ""
    rejected: bool = False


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

        model = lgb.LGBMClassifier(**LEARNED_PARAMS)
        model.fit(features.to_numpy(float), np.asarray(labels))
        return cls(model, features.columns)

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        return self.model.predict(features.reindex(columns=self.feature_names).to_numpy(float))

    def predict_proba(self, features: pd.DataFrame) -> pd.DataFrame:
        proba = self.model.predict_proba(features.reindex(columns=self.feature_names).to_numpy(float))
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


SYSTEM_PROMPT = """You investigate urban resilience to rainstorms. For one area (a block of about 2 km in Beijing) in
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
    """LLM agent that chooses tools and must cite their outputs; uncited or invented evidence is rejected."""

    name = "llm_agent"

    def __init__(
        self,
        client,
        max_calls: int = MAX_CALLS,
        extra_tools: Optional[Dict[str, Callable[[AreaCase], Dict[str, Any]]]] = None,
        tool_notes: str = "",
        drop_tools: Sequence[str] = (),
        conflict_step: bool = True,
    ):
        self.client = client
        self.max_calls = max_calls
        self.tools = {k: v for k, v in {**TOOLS, **(extra_tools or {})}.items() if k not in set(drop_tools)}
        self.tool_notes = tool_notes
        self.conflict_step = conflict_step
        self.rejections = 0
        parts = (
            list(extra_tools or {}) + [f"no_{t}" for t in drop_tools] + ([] if conflict_step else ["no_conflict_step"])
        )
        if parts:
            self.name = "llm_agent_" + "_".join(parts)

    def diagnose(self, case: AreaCase) -> Diagnosis:
        ledger = EvidenceLedger(case, self.tools)
        messages = [
            {
                "role": "system",
                "content": system_prompt(self.max_calls, list(self.tools), self.tool_notes, self.conflict_step),
            },
            {"role": "user", "content": json.dumps({"area_id": case.area_id, "event_id": case.event_id})},
        ]
        for _ in range(self.max_calls + 1):
            reply = self.client.complete_json(messages)
            messages.append({"role": "assistant", "content": json.dumps(reply)})
            if (
                reply.get("action") == "call_tool"
                and reply.get("tool") in self.tools
                and len(ledger.calls) < self.max_calls
            ):
                call_id, output = ledger.call(reply["tool"])
                messages.append(
                    {
                        "role": "user",
                        "content": json.dumps({"call_id": call_id, "output": _jsonable(output)}, default=float),
                    }
                )
                continue
            if reply.get("action") == "final":
                return self._finalise(case, ledger, reply)
            break
        self.rejections += 1
        return Diagnosis(
            case.area_id,
            "unidentifiable",
            "low",
            [c["tool"] for c in ledger.calls.values()],
            "no valid final answer",
            True,
        )

    def _finalise(self, case: AreaCase, ledger: EvidenceLedger, reply: Dict[str, Any]) -> Diagnosis:
        tools = [c["tool"] for c in ledger.calls.values()]
        mechanism, evidence = reply.get("mechanism"), reply.get("evidence", [])
        problems = ledger.verify(evidence)
        needs_evidence = mechanism not in ("unidentifiable",)
        if mechanism not in MECHANISMS or problems or (needs_evidence and not evidence):
            self.rejections += 1
            return Diagnosis(
                case.area_id,
                "unidentifiable",
                "low",
                tools,
                f"rejected: {problems or 'missing evidence or unknown mechanism'}",
                True,
            )
        confidence = reply.get("confidence") if reply.get("confidence") in ("high", "medium", "low") else "low"
        return Diagnosis(case.area_id, mechanism, confidence, tools, reply.get("rationale", ""))


def build_area_cases(
    event_id: str,
    panel: str = "2000m",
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

_SECRET = re.compile(r"(sk-[A-Za-z0-9_\-]{6,}|\*{3,}[A-Za-z0-9]{2,})")


def _redact(text: str) -> str:
    """Provider errors can echo (masked) keys; never write them to the run file."""
    return _SECRET.sub("[redacted]", text)


def load_batch_records(path: Path) -> Dict[tuple, Dict[str, Any]]:
    """Latest record per (event_id, area_id); a later successful retry replaces an earlier error."""
    records: Dict[tuple, Dict[str, Any]] = {}
    path = Path(path)
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                records[(rec["event_id"], rec["area_id"])] = rec
    return records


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

    One JSON line per case is appended to ``out_path`` as soon as it finishes; re-running with the same file skips the
    cases recorded without error, so an interrupted run resumes and failed cases are retried. Each area's conclusions
    in earlier events are fed back as memory (read from the file). ``make_policy`` is called once per worker thread,
    so every thread has its own client and the token count of each case is exact. ``areas`` restricts the run to a
    sample (see ``stratified_sample``).
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    records = load_batch_records(out_path)
    source = case_source or (lambda event_id, memory: build_area_cases(event_id, panel, memory))
    local, lock = threading.local(), threading.Lock()

    def run(case: AreaCase) -> Dict[str, Any]:
        if not hasattr(local, "policy"):
            local.policy = make_policy()
        policy = local.policy
        usage = getattr(getattr(policy, "client", None), "token_usage", None)
        before = dict(usage) if isinstance(usage, dict) else {}
        started = time.perf_counter()
        try:
            d, error = policy.diagnose(case), None
        except Exception as exc:  # recorded and retried on the next run
            d, error = None, _redact(f"{type(exc).__name__}: {exc}")[:500]
        after = dict(usage) if isinstance(usage, dict) else {}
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
        }
        with lock:
            with out_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, default=float) + "\n")
            records[(case.event_id, case.area_id)] = rec
        return rec

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for i, event_id in enumerate(event_ids):
            memory: Dict[str, List[Dict[str, Any]]] = {}
            for previous in event_ids[:i]:
                for (e, a), rec in records.items():
                    if e == previous and rec["error"] is None:
                        memory.setdefault(a, []).append({"event_id": e, "mechanism": rec["mechanism"]})
            wanted = None if areas is None else {str(a) for a in areas.get(event_id, ())}
            todo = [
                c
                for c in source(event_id, memory)
                if (wanted is None or c.area_id in wanted)
                and records.get((event_id, c.area_id), {}).get("error", "missing") is not None
            ]
            list(pool.map(run, todo))
    rows = [rec for (e, _), rec in records.items() if e in set(event_ids)]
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
    return {
        "cases": int(len(records)),
        "errors": int(records["error"].notna().sum()),
        "rejected": int(ok["rejected"].fillna(False).astype(bool).sum()),
        "mean_tools": float(ok["n_tools"].mean()) if len(ok) else float("nan"),
        "mechanisms": {str(k): int(v) for k, v in ok["mechanism"].value_counts().items()},
        "tokens": {str(k): int(v) for k, v in tokens.sum().items()} if not tokens.empty else {},
        "seconds": float(ok["seconds"].sum()) if len(ok) else 0.0,
    }
