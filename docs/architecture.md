# System Architecture & Data Interface Guide

## 1. Module Boundaries

| Package | Responsibility | Key Components |
|---|---|---|
| `urban_resilience/core/` | Shared science data types (no imports from other project packages) | `GridPanel` (type, block aggregation, on-disk format), `EventSpec` and its registry form, wet-day rules, grid cell geometry, GCJ-02/WGS-84 conversion |
| `urban_resilience/domain/` | Core agent language and ports (no imports from other project packages) | `Message`, `Conversation` (`to_record`), `AgentStep`, `ToolSpec`, `ToolRegistry`, `SubagentSpec`, `AgentContext`, `ModelPort`, `SessionStorePort`, `ToolAuditorPort` |
| `urban_resilience/application/` | Orchestration, auditing, and batch execution (depends only on `domain/`) | `AgentLoop` (ReAct loop, subagent delegation, `max_depth` guard, parent/child session ids), `StrictEvidenceAuditor` (`1e-6` citation verification, tool budget), `BatchRunner` (threads, resume from stored records, events in time order) |
| `urban_resilience/adapters/` | External protocol and storage | `JsonLLMModelAdapter` (wire format; a reply without one JSON object becomes an invalid step), `JsonlSessionStore` (redacted JSONL records and transcripts, torn-line tolerant), `area_case_to_context` / `unit_case_to_context` |
| `urban_resilience/llm/` | LLM provider clients | `EnvironmentConfiguredLLMClient` (OpenAI-compatible HTTP, key from the environment, retries with backoff, `LLMReplyError` for unusable replies), `MockLLMClient`, record/replay clients |
| `urban_resilience/data/` | Data provider contracts and the local Beijing bundle; public-data converters | `CityDataBundle` (6 providers, contract validators, rainfall product per period), `default_beijing_bundle`, `registry`, `calendar`, `static_features` (reading caches), `text_evidence` (ledgers), `gridded_precip` (Open-Meteo ECMWF IFS download), `osm_pbf` (OSM extract) |
| `urban_resilience/grid/` | Domain tools, scientific computation, offline data builds and pre-registered experiments | science: `panel`, `baseline`, `events`, `response`, `targets`, `features`, `evaluation`, `injection`, `measurement`, `survival`, `redistribution`; builds: `build`, `expanded`, `od`, `static_features`, `osm_features`, `euluc_features` (`cells`, `crs`, `text_evidence` re-export moved code); agents: `mechanism_agent`, `agentic`; orchestration: `test_run` |
| `urban_resilience/config.py`, `fileio.py` | Project paths; atomic file writes | `ProjectPaths`, `atomic_path`, `write_text_atomic` |
| `prepare_beijing_data.py` | Command line for every step (downloads, builds, evaluation, test run, post-run analyses) | |

Dependency boundaries of `domain/`, `application/`, `core/` and `data/` are enforced by AST checks in
`tests/test_agent_architecture.py`.

### Dependency direction

```
core  <-  data  <-  grid  ->  application  ->  domain
                      |  ->  adapters  ->  llm
```

- `core/` imports no other project package; `data/` imports only `core/` (and `config`, `fileio`); `grid/` reads every
  input through `CityDataBundle`. Checked by `tests/test_agent_architecture.py`.
- `data/` only reads stored data: the event registry (`data/registry.py`), the holiday calendar (`data/calendar.py`),
  rainfall products, text ledgers (`data/text_evidence.py`), panels, and the static-feature caches with their
  aggregation to units (`data/static_features.py`). Building those (screening events, computing the static caches from
  rasters and OSM, building panels) is a `grid/` step.
- Old import locations (`grid.cells`, `grid.crs`, `grid.text_evidence`, `GridPanel` from `grid.panel`, `EventSpec`
  from `grid.response`, calendar loaders from `grid.baseline`, `load_grid_events` from `grid.targets`) re-export the
  moved code.
- `grid/agentic.py` and `grid/mechanism_agent.py` assemble `ToolRegistry` + `AgentLoop` + `JsonLLMModelAdapter` per
  case; `run_policy_batch` / `run_hard_case_batch` run them through `BatchRunner` and `JsonlSessionStore`.
- `grid/test_run.py` orchestrates the one-shot run with one data bundle passed down to every step: H-A
  (`evaluation`), E1, E3/E4 (`injection`), H-B (`agentic`), real-event diagnoses and the external check
  (`mechanism_agent`), then the manifest.

## 2. Data Provider Contracts (`urban_resilience/data/interfaces.py`)

- `MobilityProvider`: returns tz-aware `GridPanel` with `longitude` / `latitude` in `cells` and `valid_hour` quality mask.
- `PrecipitationProvider` / `PrecipitationSeries`: returns tz-aware hourly/daily precipitation (`city_mean_mm`,
  `max_point_mm`) and `at_locations(lon, lat, start, end)` (WGS-84 coordinates, hours of `[start, end)`), the only
  way pipeline code reads rainfall at locations; a source that implements just this contract (e.g. gauge stations)
  plugs in unchanged. The local provider finds every `gridded_hourly_precip_<year>.npz` next to the
  default archive by itself, so a new period needs a file, not a code change. `CityDataBundle.precip_covering(start,
  end)` returns the product of a period and raises when no product covers it.
- `StaticFeatureProvider`: returns a DataFrame aligned to `unit_ids` with `b_*` time-invariant feature columns
  (per-cell features computed on the full 500 m lattice, then averaged over member cells; a `static_<panel>.csv`
  override takes precedence). It is the only source of `b_` features: event feature tables (`build-grid-features`)
  and placebo benchmarks both read it. Unit ids missing from an override, or units without any static value, raise.
- `CalendarProvider`: returns official holiday periods and adjusted workdays for baseline/placebo exclusions.
  `CityDataBundle.blocked_dates` raises when an event's year has no holiday period in the calendar.
- `EventRegistryProvider`: returns weather-only screened `EventSpec` records.
- `TextEvidenceProvider`: returns warning texts and physical impact records (or an empty disconnected object).
  Times are parsed value by value (with or without an offset; no offset = Beijing time) and unparseable ones are
  logged. An impact ledger needs a `crs` column (WGS-84, GCJ-02 or BD-09, usual spellings accepted); a located
  record in an unknown system raises instead of being shifted by a guess. Severity reads colours, 1-4 or Ⅰ-Ⅳ grades.

## 3. Failure Handling in LLM Runs

- A reply without one usable JSON object is the model's failure: the adapter returns an invalid step and the loop
  rejects it (`unparseable_reply`), scored like any other rejected answer.
- Transport and provider errors are retried by the client; a case still failing is stored with `error`, retried by
  the next run (`BatchRunner` re-runs every record with an error), and in every report counted as a failure of its
  policy (`unresolved_error`), never dropped.
- Traces keep the full exchange of every session, subagent sessions included (`subagents` in `<run>.transcripts.jsonl`).

## 4. Extension Points

- **Swap a data source or add a new city**: implement the matching Provider protocol and pass a custom
  `CityDataBundle` (e.g. `dataclasses.replace(default_beijing_bundle(), precipitation=...)`).
- **Add a tool**: register a deterministic `AgentContext -> dict` handler in `ToolRegistry`; it is automatically
  audited by `StrictEvidenceAuditor`.
- **Attach a specialist subagent**: define a `SubagentSpec` and pass it via `subagents=[...]` to `AgentLoop`,
  `LLMMechanismPolicy`, or `LLMAgentPolicy`.
- **Swap model or storage backend**: implement `ModelPort` or `SessionStorePort` under `urban_resilience/adapters/`.
