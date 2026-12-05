# District-level system (legacy aggregate view)

> This was the project README until 2026-12-04. Since 2026-11-20 the 16-district multi-agent system is an
> aggregate view only; the research line is the grid-level analysis described in the main `README.md`.
> The commands below still work and are covered by the test suite.

A research framework for anticipatory urban resilience analysis. Beijing is the main
research city, using registered 500m inflow and OD observations aggregated to 16 districts.
Shenzhen is retained only as an internal engineering fixture, not a research or validation city.
Five domain agents share a ReAct workflow, deterministic evidence tools, uncertainty quantification,
and explicit provenance.

## Requirements

- Python 3.11.x (the pinned NumPy 1.26.4 supports Python 3.9–3.12)
- Windows PowerShell 5.1+ or a POSIX shell

## Installation

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

For development and tests, install the extra tools (pytest, ruff, httpx):

```powershell
pip install -e ".[dev]"
```

Runtime and development dependencies are pinned in `requirements.txt` and
`pyproject.toml`.

## Run the full analysis

```powershell
# Beijing: real pre-event mobility + explicitly synthetic hazard scenario
python run_beijing_analysis.py

# Beijing with LLM-guided orchestration
$env:URBAN_LLM_API_KEY = "<your-key>"
python run_beijing_analysis.py --orchestration-mode llm_hybrid

# Offline LLM integration check (no API key or network required)
$env:URBAN_LLM_MODE = "mock"
python run_beijing_analysis.py --orchestration-mode llm_hybrid --mc-samples 20
```

Beijing outputs are isolated under `outputs/beijing/`: `manifest.json`,
`beijing_resilience_report.md`, CSV tables, plots, and `beijing_run.log`.
The default window has 48 hours of observed pre-event mobility and a 120-hour total horizon.
It is not a verified historical disaster. The 16-district assignment uses formal district
boundaries and area-intersection weights for approximate 500m grid squares; internal-use-only
source restrictions apply.

## Command line

```powershell
python -m urban_resilience --help
python -m urban_resilience --city Beijing --hazard rainstorm --start-hour 48 --total-hours 120
```

After `pip install -e .`, the `urban-resilience` command is also available.

The CLI prints a JSON summary. Simulator-consistency metrics are grouped under `internal_consistency`
(`rmse`, `picp_95`, `validation_kind`, `is_empirical: false`); the former top-level `rmse` and `picp_95`
keys were removed because they read as accuracy figures. Empirical scores come only from
`run_external_validation.py`.

## REST API

```powershell
uvicorn urban_resilience.api:app --host 127.0.0.1 --port 8000
```

### Main Endpoints

- `GET /health`: Health, authentication, rate-limit, registry, and async-capacity status.
- `GET /api/v1/city/zones`: Beijing's 16 district contexts. Simulation requests default to `city_name: Beijing`; `Shenzhen` is a legacy engineering fixture and is excluded from research validation.
- `POST /api/v1/resilience/simulate`: Runs a synchronous simulation and stores isolated artifacts in `outputs/api_runs/<run_id>/`.
- `POST /api/v1/resilience/submit`: Returns HTTP 202 and executes through the bounded asynchronous worker pool.
- `GET /api/v1/resilience/runs/{run_id}`: Retrieves pending, running, success, or failed state from the shared registry.
- `GET /api/v1/resilience/runs/{run_id}/plots/{plot_type}`: Streams `curve`, `map`, or `dashboard` from an isolated run.
- `GET /api/v1/resilience/plots/{plot_type}`: *(Deprecated)* Streams plots from the latest successful run.

Interactive OpenAPI documentation is available at `/docs`.

### Security, Persistence & Concurrency

1. **Authentication (`URBAN_API_KEY`)**:
   - Empty keys enable open local-development mode. Production deployments must set a key and supply `X-API-Key` for all `/api/v1/resilience/*` endpoints.
2. **Rate Limiting (`URBAN_RATE_LIMIT_PER_MINUTE`)**:
   - Sliding-window limiting per client IP, default 60 requests/minute. The limiter is process-local; use a gateway for a global distributed limit.
3. **SQLite Run Registry**:
   - `URBAN_REGISTRY_DB_PATH` selects the database (default `outputs/api_runs/registry.sqlite3`). WAL transactions allow multiple Uvicorn workers to share run status and completed results across process restarts.
   - `URBAN_REGISTRY_MAX_ENTRIES` (default 100) and `URBAN_REGISTRY_TTL_SECONDS` (default 86400) evict old registry records. Eviction returns 404 but never deletes run artifacts.
4. **Bounded Asynchronous Execution**:
   - `/simulate` blocks until completion. `/submit` uses `URBAN_ASYNC_WORKERS` (default 2) and `URBAN_ASYNC_QUEUE_SIZE` (default 8), returning 503 when capacity is exhausted instead of creating unbounded threads.
   - Completed and failed states are persistent. A crashed process cannot resume an in-flight computation; deploy a durable external job queue if exactly-once recovery is required.

#### Production Configuration Example

```powershell
$env:URBAN_API_KEY = "<generate-a-long-random-secret>"
$env:URBAN_RATE_LIMIT_PER_MINUTE = "120"
$env:URBAN_REGISTRY_DB_PATH = "./outputs/api_runs/registry.sqlite3"
$env:URBAN_ASYNC_WORKERS = "2"
$env:URBAN_ASYNC_QUEUE_SIZE = "8"

uvicorn urban_resilience.api:app --host 0.0.0.0 --port 8000 --workers 4
```

## Beijing Data Registration

`data/AI_Resilience/beijing_registry.json` registers the active HDF5 files, SHA-256 hashes,
per-file time resolution, internal-use license, selection biases, excluded low-quality intervals,
and the default analysis window. The active scenario uses inflow `top10p` and the expanded OD
`top30k` (29,999 pairs, 47 without matching coordinates). `BeijingMobilityLoader` streams these
files in chunks, verifies exact timestamp continuity, and returns a pre-event-only network plus
a forecast baseline extended from the last pre-event 24-hour cycle, or the 168-hour cycle when
available; post-event observations never enter domain agents. Set `URBAN_BEIJING_REGISTRY` to use
a registry file outside the source tree.

`data/AI_Resilience/beijing_mobility_sources.json` also registers the extracted full inflow,
full OD, and raw `final` files. Full inflow is not silently used: sampled windows contain negative
values and very sparse active-grid coverage, while `final` additionally contains out-of-range
future timestamps, nonstandard gaps, and one unmatched grid. These sources remain available for
owner-guided cleaning, not as verified replacements for the active scenario.

The active mobility registry is `observed + verified`: the owner confirmed persons per 15-minute
interval, Asia/Shanghai time, GCJ-02 coordinates, and internal research use. Invalid or missing cells
are excluded without imputation and recorded in quality audits. Public context is registered separately in
`data/beijing_sources/source_manifest.json`: WorldPop R2025A (modeled estimate), OSM PBF
(current, coverage-limited), Copernicus DEM, and Open-Meteo/ERA5 hindcast weather.
`data/beijing_context/` contains 16 district geometries, area-intersection grid weights,
and source-specific static attributes. Geofabrik's Beijing PBF is the primary OSM source;
the national PBF remains a fallback. The primary context is current and coverage-limited; a complete
2024-05-19 historical road/POI extract is registered separately in
`data/beijing_sources/raw/historical_osm_20240519.json`. The Beijing water-bureau rainfall resource
requires a registered account; metadata is never treated as measurements. Official statistical
yearbook metrics, quantitative warning thresholds, and reliable-news event evidence are registered
with explicit spatial and coverage limitations. NOAA ISD provides single-airport observed hourly
station data (`data/beijing_sources/noaa_hourly.json`), not full 16-district coverage. District-level
drainage capacity remains unavailable. CMA GRAPES historical model forecasts are registered, but the
API does not expose exact initialization runs. All 16 district GDP records have official sources in
`data/beijing_sources/gdp_2023.json`, cross-checked against official district documents and Beijing
Statistical Yearbook 2024 table 3-4. Per-capita values are reported or transparently derived from
official GDP and population. Any remaining
OSM gaps are explicitly degraded, not treated as observed zeros. Beijing real-mobility scenarios
do not constitute historical validation.

To rebuild public data and event packages:

```powershell
python prepare_beijing_data.py download
python prepare_beijing_data.py build-context
python prepare_beijing_data.py build-terrain   # DEM slope attributes only, no full rebuild
python prepare_beijing_data.py build-events
python prepare_beijing_data.py build-controls
python prepare_beijing_data.py validate
# or all five stages
python prepare_beijing_data.py all
```

Twelve Beijing event packages are registered under `data/external/BJ_*`. The core
`od_mobility_hindcast` scope contains three events:

- `BJ_20240423_RAIN_HINDCAST`
- `BJ_20240519_RAIN_HINDCAST`
- `BJ_20240525_RAIN_HINDCAST`

Their complete pre-event, hazard, and recovery windows are inside registered OD coverage, with observed
16-district OD matrices and complete zone-hour weather. The other packages are auxiliary activity-only
or ex-ante scenario diagnostics, not core accuracy evidence. Core provenance is component-specific:
mobility and OD are verified; weather is hindcast; physical impacts are partial or unavailable; static
context remains coverage-limited. All three core events are calibration data and cannot support an
independent-test PASS.

The unified research-asset layer (`beijing_research_assets.py`) also exposes registered historical
OSM, 16-district rainwater-utilization statistics, district flood-risk-map background, reliable-news
event evidence, quantitative warning thresholds, and holiday overlap flags. Rainwater utilization is
not drainage capacity; risk maps and news are not complete event-impact ledgers. Event-aligned
historical OSM is activated automatically when a registered extract exists. Two additional full-OD
`non_event_control` packages support false-response and normal-rhythm diagnostics. The machine-readable
inventory is maintained at `data/beijing_sources/research_asset_inventory.json` by the validation stage.

## External Validation Pipeline

The core pipeline evaluates Beijing mobility hindcasts using only pre-event activity and OD as model
inputs. Post-event activity and OD are evaluation-only. Observed 24-hour activity normalization is
separate from the meteorological lead time. Auto-discovery runs all three core OD events:

```powershell
# Run all core Beijing OD hindcasts:
python run_external_validation.py --monte-carlo 20

# Run one explicit core event:
python run_external_validation.py --event-id BJ_20240525_RAIN_HINDCAST --monte-carlo 20

# Run a full-OD non-event reference:
python run_external_validation.py --event-id BJ_20240508_NON_EVENT_CONTROL --monte-carlo 20

# Include auxiliary activity-only and synthetic diagnostics during auto-discovery:
python run_external_validation.py --include-diagnostics --allow-unverified

# Run the isolated CI fixture:
python run_external_validation.py --data-root tests/fixtures/external --event-id minimal_event --dry-run
```

Outputs are exported to `outputs/external/<event_id>/`. Current core reports:

- [`BJ_20240423_RAIN_HINDCAST`](outputs/external/BJ_20240423_RAIN_HINDCAST/report.md)
- [`BJ_20240519_RAIN_HINDCAST`](outputs/external/BJ_20240519_RAIN_HINDCAST/report.md)
- [`BJ_20240525_RAIN_HINDCAST`](outputs/external/BJ_20240525_RAIN_HINDCAST/report.md)

Baselines are 24h/168h seasonal naive forecasts and a Ridge AR(1,24) fitted only on pre-event
activity; the former fixed-attenuation AR and hazard-fitted static Ridge have been removed.
Core scientific-gate failure returns exit code 3; runtime and data-policy errors return 1 and 2.

### Current External Validation Status

The three core OD rain events use 20 Monte Carlo draws. They are admitted by a weather/data-quality
rule: NOAA airport daily total >= 25 mm or ERA5 district daily maximum >= 25 mm; the full window must
be inside OD coverage; neither the event nor its 168h reference may be within one day of an official
holiday. Over the usable inflow record (2023-09-01 to 2024-07-07), that rule admits exactly these
three events; after the 2024-04-08 to 2024-05-15 registry exclusion, only `BJ_20240525` remains usable.

| Event | Baseline skill (gate >= 2%) | PICP | Max-loss error | Spatial excess-loss rho | Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `BJ_20240423_RAIN_HINDCAST` | — | — | — | — | **QUALITY-EXCLUDED** |
| `BJ_20240519_RAIN_HINDCAST` | — | — | — | — | **QUALITY-EXCLUDED** |
| `BJ_20240525_RAIN_HINDCAST` | **4.66%** | 62.1% | 61.76% | -0.12, p = 0.65 | FAILED |

- **Registry exclusion 2024-04-08 to 2024-05-15 (decided 2026-11-20)**: a citywide collection artifact,
  not behaviour. Every day (weekdays, weekends, Labour Day) sits at 22-29M persons versus 40-45M normal
  weekdays, with the weekday hourly shape preserved but scaled 0.45-0.70 in every hour and all 16 districts.
  `BJ_20240423` lies inside it and the `BJ_20240519` pre-event week crosses its 05-16 end, so both are
  rejected by `ExternalDataLoader` (auto-discovery skips them; an explicit `--event-id` exits with code 2).
  Their earlier results (0.23% / 0.01% skill, 89.4% / 22.7% PICP) were computed on contaminated baselines
  and must not be cited. The `BJ_20240410` and `BJ_20240508` non-event controls are excluded as well.

- **Core OD and weather coverage: PASS** for the remaining event: full-window observed OD, no gravity
  fallback, complete 16-zone hourly hazard forcing.
- **2024-05-25** is the only event exceeding the 2% baseline-skill gate and the only one whose
  city-level daily mobility drop (-21% week over week) lies outside routine fluctuation. Its ERA5
  forcing (district daily max 19 mm, peak intensity 0.09) understates the airport station's 67 mm;
  predicted maximum loss is 3.6% against 65% observed. Its pre-event window contains the `0519`
  event, and the mobility outcome was inspected before registration, so it is calibration data only.
- **Independent test status: BLOCKED**: all core events are calibration data. A frozen OD-covered test
  event selected by the rule above is required before any generalization claim; none remains in the
  current record.
- **Physical-impact and ex-ante accuracy: BLOCKED**: complete 16-district physical impacts, audited
  drainage exposure, and archived quantitative forecasts with exact issue/initialization times remain
  unavailable. Local impact records stay missing rather than becoming observed zeros.
- **Hybrid validation characteristics**: core temporal, flexibility, predictability, spatial, and OD
  features use pre-event observations. Functional features use static urban context. Weekly profiles
  require a 168-hour pre-event window; shorter windows use explicit fallbacks.
- **Real data requirements**: see [`data/external/README.md`](data/external/README.md). Additional
  events must be selected by preregistered warning/weather and data-quality criteria, not model score.

## Hierarchical Multi-Agent Orchestration

The framework employs a strict hierarchical supervisor-subagent orchestration architecture:

- **Lifecycle Flow**: `SupervisorAgent` -> `TaskPlanner` -> `TaskScheduler` -> `DomainSubagents` (Temporal, Flexibility, Predictability, Spatial, Functional) -> `EvidenceBus` -> Targeted Follow-up Inquiry -> `SynthesisSubagent`.
- **Follow-up Resolution & Coordination Truthfulness**: Deterministic and LLM follow-ups record task resolution status (`refined`, `SUCCESS`, `DEGRADED`). The supervisor uses `is_follow_up_success_status()` to verify that `"refined"` outcomes count as successful follow-ups. If measurable feature or evidence deltas occur, `coordination_status` is marked `"exercised"` (`coordination_exercised = True`); if follow-ups executed without measurable delta, the status truthfully remains `"followed_up_no_effect"`.
- **Failure Propagation & Strict Evidence Gate**: In default mode (`strict=True, allow_degraded=False`), any missing or failed domain perspective aborts synthesis and raises `IncompleteEvidenceError`. The API surfaces this as HTTP `503 Service Unavailable`, and the CLI exits with code 1.
- **Timeout & Retry Semantics**: Task execution enforces timeout tracking via `ThreadPoolExecutor` and wait timeouts. When a task times out, the scheduler cancels pending unstarted tasks and immediately records `FAILED`. Because standard CPython threads cannot be forcibly killed asynchronously, the timed-out thread may continue executing until completion in the background (cooperative, non-preemptive). By default, timed-out tasks do not retry (`retry_on_timeout=False`) to prevent concurrent execution conflicts. For true preemptive hard interruption, process isolation (e.g., `ProcessPoolExecutor`) is required. Additionally, `TaskScheduler(max_retries=1)` acts as a default upper bound capping task retries (`min(task.max_retries, scheduler.max_retries)`); explicitly pass `max_retries=None` to allow task definitions to govern their own retry counts.
- **Run Manifest & Output Paths**: Every execution produces an auditable run manifest (`RunManifest`) recording DAG tasks, dependency resolution, execution status, errors, and end-to-end duration. Output paths depend on the execution entry point:
  1. **Full Pipeline (`pipeline.py`)**: `outputs/orchestration/run_pipeline_<random_seed>/manifest.json`. Runs with the same `random_seed` will overwrite this file; to preserve individual run audit records, vary the seed or invoke `SupervisorAgent.run()` directly.
  2. **API Simulation (`api.py`)**: `outputs/api_runs/<run_id>/manifest.json` (per-run isolated directory with accompanying plots and CSV summaries).
  3. **Direct Supervisor Invocation (`SupervisorAgent.run()`)**: `outputs/orchestration/<run_id>/manifest.json` (where `<run_id>` is an execution UUID, e.g. `run_3a1b2c4d5e`).
  4. **External Validation (`external_evaluator.py`)**: `outputs/external/<event_id>/manifest.json`.

## LLM Hybrid Orchestration (`llm_hybrid`)

In addition to the deterministic rule-based baseline, the system supports LLM-guided ReAct domain subagents and hierarchical supervisor review:

- **Activation**: Via `--orchestration-mode llm_hybrid` in CLI, or `"orchestration_mode": "llm_hybrid"` in API requests, or environment variable `URBAN_ORCHESTRATION_MODE="llm_hybrid"`.
- **Environment & API Key Safeguards**:
  - Requires `URBAN_LLM_API_KEY` when targeting production LLM providers.
  - In development and CI testing, setting `URBAN_LLM_MODE="mock"` instantiates `MockLLMClient` with deterministic tool response generation.
  - If `llm_hybrid` is requested without `URBAN_LLM_API_KEY` (and without mock mode), API requests return HTTP `422 Unprocessable Entity` and the CLI exits cleanly with error code 2, preventing unhandled exceptions.
- **Anti-Fabrication Tool Boundary**: Subagents are strictly forbidden from generating numeric values in prompt text. All feature values must be computed by deterministic Python tools (`urban_resilience/tools/`) and referenced via `evidence_refs` matching executed tool call IDs. Unreferenced or mismatched values are rejected by `FeatureReport` validation.
- **Two-Round Bounded Supervisor Review**: Supervisor conducts at most 2 rounds of review, evaluating cross-domain conflicts and scheduling targeted inquiries (`targeted_inquiry`). When inquiries complete, `EvidenceBus.merge_zone_evidence()` merges zone metrics without dropping non-targeted zones, and `zone_features` are dynamically updated.

## Multi-Target Predictor Integration & Output Provenance (`urban_resilience.prediction`)

> [!IMPORTANT]
> **Predictor Role**: `predictor_role = "engineering_baseline"` (Engineering Pipeline Baseline).
> The multi-target predictor is trained on synthetic physical simulator labels and serves strictly as an engineering pipeline baseline.
> Empirical accuracy improvement or outperforming traditional baselines is unverified on real disaster data and is NOT claimed.

- **Prediction Provenance Contract (`PredictionProvenance`)**:
  All predictions expose explicit origin metadata across API (`/simulate`, `/runs/{run_id}`), CLI (`--json-output`), and `metrics.json`:
  - `summary_metric_source`: `"trained_model"` when trained weights are loaded and features assembled; `"monte_carlo_physics"` during default fallback.
  - `curve_source`: Always `"monte_carlo_physics"` (the high-resolution timeseries trajectory is computed by the physics-based Monte Carlo engine).
  - `curve_metric_source`: `"monte_carlo_physics"` (curve-derived metrics like `peak_loss_hour` and `resilience_triangle_area` strictly reflect the Monte Carlo simulation curve).
  - `external_temporal_metric_source`: `"monte_carlo_physics"` (time-series RMSE, MAE, and PICP metrics in external validation strictly compare against the physics trajectory curve).
  - `metric_sources`: Fine-grained provenance dictionary explicitly mapping each indicator:
    - `maximum_activity_loss`, `recovery_time_hours`, `cumulative_activity_loss`: `"trained_model"` (or `"monte_carlo_physics"` on fallback).
    - `peak_loss_hour`, `resilience_triangle_area`: `"monte_carlo_physics"`.
  - `summary_interval_source`: `"conformal"` (calibrated summary metrics), `"uncalibrated"`, or `"monte_carlo_quantile"`. The legacy `interval_source` remains an alias for this field.
  - `curve_interval_source`: Always `"monte_carlo_quantile"`; conformal calibration is not applied to the hourly physics trajectory.
  - `model_status`: `"trained_model"`, `"untrained_fallback"`, or `"insufficient_features"`.
  - `model_version` & `feature_schema_version`: Semantic schema versions (`1.0.0`).
  - `artifact_hash`: SHA-256 digest of loaded model file.
  - `training_label_source`: Label origin of the loaded predictor (`"synthetic_simulator"` for synthetic pipelines, `"none"` for fallback, `"unknown"` for untagged legacy models).
  - `engineering_only`: Boolean flag indicating whether the predictor was trained on synthetic engineering data (`True`) or empirical disaster telemetry (`False`).
  - `training_event_ids`: List of disaster/hazard event identifiers used in the training split.
- **Dual-Mode Operation**:
  - `untrained_fallback`: Default baseline. When no serialized model artifact exists, executes the physics-based Monte Carlo engine without claiming ML predictions.
  - `trained_model`: When a valid model artifact is supplied, verifies SHA-256 integrity (`artifact_hash`), ensures `model_version == "1.0.0"` and `feature_schema_version == "1.0.0"`, validates fitted estimators, assembles features strictly via `FeatureAssembler(strict=True)` (requiring exposure features including `drainage_capacity`), loads embedded `training_metadata`, and produces predictions with conformal confidence intervals (`ConformalIntervalCalibrator`). When `engineering_only=True`, APIs, CLI, and reports render explicit synthetic warning banners so users are never misled into treating synthetic weights as empirical benchmarks.
  - `FeatureAssembler` defaults to `strict=True`: Never silently imputes missing exposure features or agent metrics. Any missing feature raises `ValueError`, causing the supervisor to catch and safely record `insufficient_features`.
- **Drainage Data Availability**:
  - The 12 Shenzhen urban zones define `drainage_capacity` ($30-65$ mm/h) synthesized according to municipal drainage engineering standards (GB 50014; $30-40$ mm/h in older districts, $50-65$ mm/h in high-tech districts). Real in-situ municipal sensor telemetry remains unlinked.
- **Engineering Smoke Test Status**: Model loading fixtures in unit tests verify serialization and schema validation mechanics. They are engineering verification tests, not empirical benchmarks.
- **Hazard Profiles**: Rainstorm, urban flood, typhoon, extreme heat, and transit failure use distinct temporal forcing, spatial exposure, loss-depth, and recovery parameters in `data/hazard_profiles.py`. These are explicit synthetic scenario heuristics, not calibrated physical hazard models.
- **Evidence Support, Not Statistical Confidence**: Domain and spatial `confidence` values are heuristic data-support scores derived from temporal coverage, finite values, nondegenerate variation, and static attribute completeness. They are not frequentist or Bayesian confidence levels; `confidence_basis` records the semantics.

## Four-Group Ablation Experiments & Synthetic Protocol (`urban_resilience.experiments`)

A reproducible multi-seed experiment runner and disjoint synthetic dataset pipeline:

1. **Ablation Groups**:
   - `fixed_features`: Fixed deterministic baseline without adaptive follow-up (`orchestration_mode="deterministic"`, `enable_follow_ups=False`).
   - `single_domain_adaptive` (alias `single_adaptive`): Single-domain LLM reference (NOT a monolithic single-agent baseline; all 5 domains are evaluated, but only one specified domain, e.g., `"temporal"`, uses LLM ReAct while the other 4 use deterministic rules; do NOT use "single-agent" to refer to this reference ablation), follow-ups disabled (`enable_follow_ups=False`).
   - `multi_uncoordinated`: Full multi-agent ReAct subagents across all 5 domains without supervisor cross-round review or coordination (`enable_follow_ups=False`).
   - `multi_coordinated`: Full multi-agent orchestration with supervisor review, conflict detection, and coordinated follow-ups (`enable_follow_ups=True`). If no localized cross-domain conflict exists, the default synthetic case reports `conflict_resolution_rate = N/A`; conflict-targeted behavior is covered by a controlled integration test.

2. **Multi-Seed Execution & Statistical Aggregation**:
   - Accepts multiple random seeds via `event_seeds: List[int] = [42, 43, 44]`.
   - Runs all 4 groups on each seed and aggregates across seeds, reporting:
     - Sample Mean ($\bar{x}$)
     - Sample Standard Deviation ($s$)
     - Student's $t$ 95% Confidence Interval ($[\bar{x} - t_{n-1, 0.975} \frac{s}{\sqrt{n}}, \bar{x} + t_{n-1, 0.975} \frac{s}{\sqrt{n}}]$)
   - Automatically exports `experiment_summary.csv` (aggregated metrics), `experiment_raw_runs.csv` (per-seed per-group run logs), and `experiment_report.md`.

3. **Synthetic Dataset & Disjoint Protocol (`urban_resilience.prediction`)**:
   - `build_synthetic_dataset`: Builds train, calibration, and test splits with pairwise disjoint event seeds (`train_seeds ∩ cal_seeds = ∅`, etc.).
   - Explicitly stamps `label_source = "synthetic_simulator"` and `engineering_only = True` across splits and evaluation metrics.
   - `train_and_calibrate_synthetic_predictor`: Fits the predictor on the train split only and calibrates conformal non-conformity quantiles on the calibration split only.

```powershell
# Run synthetic four-group experiment suite across 3 seeds:
python -c "from urban_resilience.experiments import run_four_group_experiments; suite = run_four_group_experiments(event_seeds=[42, 43, 44], engineering_only=True); print(suite.to_markdown())"
```

All runs without verified empirical ground-truth datasets are stamped with `engineering_only = True`. Attempting to set `engineering_only = False` raises `ValueError("Real empirical validation is BLOCKED: engineering_only=False requires a verified data loader.")`, enforcing pipeline truthfulness until verified empirical historical disaster datasets are connected.

> [!NOTE]
> **Default synthetic conflict scope**: the bundled synthetic event currently produces domain anomalies but no localized cross-domain conflict. The audit table therefore reports `conflicts_detected = 0`, `anomalies_detected > 0`, and `conflict_resolution_rate = N/A`. `multi_coordinated` can still report `coordination_status = "exercised"` when a follow-up produces an information/evidence delta; this is not evidence of conflict resolution. The conflict-targeted resolution path is exercised separately by `tests/test_core_fixes.py::test_supervisor_conflict_targeted_coordination_integration`.

## Disaster Event Intelligence Scaffold (`urban_resilience.event`)

- **Status**: `STATUS = "scaffold_offline"`
- Provides offline bulletin parsing, schema structuring (`HazardBulletin`), and official source verification (`OfficialSourceVerifier`).
- External live bulletin ingestion remains **BLOCKED** pending verified municipal open-data feeds.
  Observed OD mobility hindcasts are available for calibration diagnostics; independent ex-ante
  forecast and physical-impact validation remains **BLOCKED**.

## Tests and lint

```powershell
python -m pytest -q
python -m ruff check .
```

All `pytest` test suites redirect generated files and logs to isolated temporary directories (`tmp_path`) and strictly do not modify repository `outputs/`.

### Engineering Validation Coverage

The test suite covers the following design contracts in addition to happy-path execution:

- **Conflict taxonomy**: `EvidenceBus` distinguishes `cross_domain`, `anomaly`, and `invalid` records. Only localized cross-domain conflicts enter `conflict_resolution_rate`; anomalies and unlocalized conflicts are counted separately.
- **Conflict-targeted coordination**: a controlled Supervisor integration test builds a cross-domain `spatial`/`flexibility` conflict, delegates to the conflicting zone, applies a refined follow-up, and verifies `conflicts_resolved > 0`. Unrelated-zone and anomaly-only counterexamples verify that resolution is not over-counted.
- **Audit truthfulness**: `AuditMetrics` returns `N/A` when a denominator is absent (no tool calls, no conflicts, no feature values) instead of displaying false 100% values. Fabricated numeric claims increment rejection counters.
- **Strict failure semantics**: `allow_degraded=False` is tested with an injected failing subagent/tool and must raise; `allow_degraded=True` records degraded/failed status without masking it.
- **Reproducibility**: `CachingLLMClient`/`ReplayLLMClient` record and replay JSONL LLM transcripts offline; replay fails loudly on a missing prompt hash.
- **Fixture integrity**: `FixtureEventSource.verify_source()` validates every checksum listed in `PROVENANCE.json`; tampering or deleting any fixture file returns `False`.
- **Single-domain semantics**: `single_domain_adaptive` is explicitly a single-domain reference, not a monolithic single-agent baseline.
- **Predictor scope**: synthetic predictor artifacts are engineering baselines; reports and API/CLI surfaces carry scope warnings and do not claim empirical accuracy.

Representative tests: `tests/test_core_fixes.py`, `tests/test_experiments_runner.py`, `tests/test_llm_followup_propagation.py`, `tests/test_predictor_integration.py`, and `tests/test_external_validation.py`.

### Comprehensive Health Check (`check_all.py`)

For full-suite verification prior to commits or release milestones, run:

```powershell
python check_all.py
```

`check_all.py` executes a 5-stage pipeline sequentially:
1. **Linting**: `python -m ruff check .`
2. **Test Suite**: `python -m pytest -q`
3. **Beijing Data Contract**: `python prepare_beijing_data.py validate`
4. **Beijing Research Scenario**: `python run_beijing_analysis.py --mc-samples 20`
5. **Beijing Core OD Hindcast Validation**: `python run_external_validation.py --monte-carlo 20`

A core scientific-gate failure returns exit code 3 and makes the comprehensive check fail; it is
not hidden as a successful execution. Calibration-only reports cannot produce a formal test PASS.

> [!NOTE]
> Because stages 3–5 execute end-to-end pipelines, `check_all.py` **will write to and update repository baseline artifacts under `outputs/`** (including logs, prediction tables, and validation figures). For routine day-to-day development, run `pytest` directly to guarantee outputs immutability.

## Workspace and Version Control

Version source code, tests, documentation, small registries, district context, and event metadata
(`event.json`, `PROVENANCE.json`, and `quality.json`). Do not commit original HDF5/PBF/TIFF data,
raw downloads, generated `activity.csv`/`od.csv`/weather tables, district-metric caches, run outputs,
or the generated `research_asset_inventory.json`. These remain local for licensing, size, and
reproducibility reasons; event builders regenerate derived tables, and the validation stage rebuilds
the inventory. Use selective staging rather than `git add data` or `git clean`.

## Project layout

```text
urban_resilience/
  agents/        ReAct domain agents and evidence synthesis
  data/          city registry, Beijing real-mobility, and internal synthetic fixtures
  event/         offline disaster event intelligence and bulletin parser scaffold
  experiments/   four-group ablation experiment suite runner
  llm/           LLM client abstractions and mock client for test isolation
  orchestration/ hierarchical Supervisor, subagents, EvidenceBus, and review loop
  outputs/       prediction tables and visualizations
  prediction/    multi-target ML predictor, FeatureAssembler, and conformal calibrator
  tools/         deterministic computational tools across 5 resilience domains
  validation/    evaluator, baselines, ablations, calibration, external pipeline
  api.py         FastAPI endpoints and request validation
  api_runtime.py SQLite run registry, bounded executor, shared API responses
  cli.py         command-line interface
  pipeline.py    end-to-end orchestrator
tests/           unit, integration, and regression tests
check_all.py     comprehensive CI and local integration check
prepare_beijing_data.py  Public data download, context, events, and validation
run_beijing_analysis.py  Beijing research-city entry point
run_full_city_analysis.py  Legacy internal synthetic regression entry point
run_external_validation.py  Beijing core OD hindcast and explicit diagnostics
```

## Notes and limitations

- Beijing uses registered real pre-event inflow/OD observations with internal-use restrictions; its default hazard and internal reference outcomes are synthetic scenarios.
- Terrain exposure is city-relative (`urban_resilience/data/terrain.py`): the low-lying index ranks
  zones by elevation within the analysed city (lower half only), and a separate flash-flood index uses
  the DEM-derived share of terrain steeper than 15° (Copernicus DSM block-averaged to ~150 m so
  buildings do not read as slopes). Rain and flood hazard intensity uses the larger of the two, so
  steep districts such as Mentougou and Fangshan are no longer scored as the safest. Coefficients are
  heuristic, not calibrated against observed impacts; the internal synthetic reference still uses its
  original absolute-elevation proxy.
- Internal simulator-consistency evaluation (`SimulatorConsistencyEvaluator`, baselines, ablations,
  calibration) scores predictions against simulated reference curves that share the synthesis model's
  loss/recovery functional form. These are internal-consistency diagnostics
  (`ValidationResult.validation_kind == "internal_simulator_consistency"`, `is_empirical == False`);
  outperforming baselines there is expected by construction and is not accuracy evidence.
  `HistoricalEventEvaluator` remains as a deprecated alias.
- Core external validation is limited to full-window OD-covered observed hindcasts. It uses real zone-hour weather and observed post-event mobility only for evaluation; it is not ex-ante or physical-impact validation.
- The 16-district mapping uses DataV district boundaries and approximate 500m square intersections, with 28 edge grids on nearest-centroid fallback. WorldPop is modeled, OSM is a current coverage-limited snapshot, and drainage/quantitative official forecasts/impacts remain authorization-gated.
- Shenzhen is an internal engineering fixture, not an empirical benchmark or research city.
- Beijing disables summary-only trained predictors until a curve-consistent model with audited real-event labels is available.
- The API retains `Shenzhen` for legacy engineering regression; model artifacts are city-isolated.
- The model is a research prototype and must not be used for real emergency decisions.
