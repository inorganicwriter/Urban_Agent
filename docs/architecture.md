# System Architecture & Data Interface Guide

## 1. Module Boundaries

| Package | Responsibility | Key Components |
|---|---|---|
| `urban_resilience/domain/` | Core agent language and ports (zero external I/O or upper-layer imports) | `Message`, `Conversation`, `AgentStep`, `ToolSpec`, `ToolRegistry`, `SubagentSpec`, `AgentContext`, `ModelPort`, `SessionStorePort`, `ToolAuditorPort` |
| `urban_resilience/application/` | Orchestration, auditing, and batch execution (depends only on `domain/`) | `AgentLoop` (ReAct loop, subagent delegation, `max_depth` guard), `StrictEvidenceAuditor` (`1e-6` citation verification), `BatchRunner` |
| `urban_resilience/adapters/` & `urban_resilience/data/` | External protocol, storage, and data translation | `JsonLLMModelAdapter`, `JsonlSessionStore` (redacted JSONL & parent-child transcripts), `CityDataBundle` (6 data providers + contract validators), `default_beijing_bundle` |
| `urban_resilience/grid/` | Domain tools, scientific computation, and pre-registered experiments | `panel`, `baseline`, `events`, `response`, `targets`, `features`, `evaluation`, `injection`, `measurement`, `survival`, `mechanism_agent`, `agentic`, `test_run` |

Dependency boundaries are automatically enforced by AST checks in `tests/test_agent_architecture.py`.

## 2. Data Provider Contracts (`urban_resilience/data/interfaces.py`)

- `MobilityProvider`: returns tz-aware `GridPanel` with `longitude` / `latitude` in `cells` and `valid_hour` quality mask.
- `PrecipitationProvider` / `PrecipitationSeries`: returns tz-aware hourly/daily precipitation (`city_mean_mm`, `max_point_mm`, `at_locations`).
- `StaticFeatureProvider`: returns a DataFrame aligned to `unit_ids` with `b_*` time-invariant feature columns.
- `CalendarProvider`: returns official holiday periods and adjusted workdays for baseline/placebo exclusions.
- `EventRegistryProvider`: returns weather-only screened `EventSpec` records.
- `TextEvidenceProvider`: returns warning texts and physical impact records (or an empty disconnected object).

## 3. Extension Points

- **Swap a data source or add a new city**: implement the matching Provider protocol and pass a custom `CityDataBundle` (e.g. `dataclasses.replace(default_beijing_bundle(), precipitation=...)`).
- **Add a tool**: register a deterministic `AgentContext -> dict` handler in `ToolRegistry`; it is automatically audited by `StrictEvidenceAuditor`.
- **Attach a specialist subagent**: define a `SubagentSpec` and pass it via `subagents=[...]` to `AgentLoop`, `LLMMechanismPolicy`, or `LLMAgentPolicy`.
- **Swap model or storage backend**: implement `ModelPort` or `SessionStorePort` under `urban_resilience/adapters/`.
