# Urban Resilience at Grid Scale (Beijing)

Research code for measuring, diagnosing and anticipating how small areas of Beijing respond to rainstorms, using
Gaode hourly inflow and OD mobility at 1 km. The questions are the original ones: how much activity is lost, how fast
and how far it recovers and what the response curve looks like, whether finer resolution adds information, whether
the loss can be anticipated, why it happened (which mechanism dominated), and whether an LLM agent helps. Each is
answered with the same placebo calibration: a claim counts only if it does not appear just as well on ordinary days
at the same clock time.

The primary spatial unit is 1 km. Calibration uses four 2023-2024 events; the 2026 test period has six eligible events.
Everything that does not need an LLM key has been run on the server. Before the one-shot `run-test --yes`, the
test-period data are rebuilt with the current code and checked (`docs/server_data_integration.md`).

## Where things stand

| Question | Experiment | 1 km calibration (2023-24) | 1 km test (2026, no LLM) |
|---|---|---|---|
| Is there a citywide shock beyond placebo days? | E1 gate (`shock_loss`) | 2 of 4 events pass (3 of 4 under the pre-registered `cumulative_loss` gate) | 4 of 6 pass (none under the pre-registered gate) |
| How fast and how far does activity recover? | Recovery vs placebos (exploratory) | Duration not identifiable; level only in 05-24/25, decay in 05-24/25 and 09-08; citywide curve inconclusive (Fisher p = 0.096 by hours above the placebo band, 0.036 by area) | After the test run (`measure`) |
| Does finer resolution add information? | Same tests at 1/2/4 km and district (exploratory) | No evidence that 1 km identifies more; event x metric pairs 10 / 11 / 10 / 6 (counts only) | After the test run (`measure`) |
| Do pre-event mobility rhythms predict the response? | H-A | Primary (placebo benchmark): not supported (Fisher p = 0.99); interval rule: supported | Primary (placebo benchmark): inconclusive (Fisher p = 0.35); interval rule: supported |
| Can the dominant mechanism be identified? | E3, semi-synthetic | Macro-F1: fixed rules 0.44, learned classifier 0.52 (CV with events that share placebo days held out together; 0.59 when they were split) | Fixed rules 0.54, learned classifier 0.58 |
| Does an LLM agent add to the baselines? | E3 / E4 / real events; H-B hard cases | Not run | Waiting for `URBAN_LLM_API_KEY` (8,760 pre-registered cases incl. 1,200 hard cases, plus about 2,000 exploratory ones) |

System architecture and data provider contracts are documented in `docs/architecture.md`; integrating the
test-period data on the server and running the test (API key included) in `docs/server_data_integration.md`;
`prepare_beijing_data.py survival-table` builds the summary table from the outputs.

## Layout

```text
urban_resilience/grid/      the grid-level research code (cells.py, crs.py, text_evidence.py re-export moved code)
  panel.py, build.py, expanded.py, od.py                     building mobility panels (500 m, 1 km, 2 km, OD)
  events.py, targets.py, baseline.py, response.py            event screening, counterfactual baseline, labels,
                                                             placebo tests, net beyond-city 4R metrics
  features.py, static_features.py, osm_features.py,          pre-event features (leakage-guarded); building the
  euluc_features.py                                          static caches (population, terrain, OSM, EULUC 2.0)
  evaluation.py                                              hypothesis A (placebo-benchmarked)
  redistribution.py                                          OD demand redistribution (descriptive)
  agentic.py                                                 H-B: hard-unit triage, controllers, paired test
  mechanism_agent.py                                         mechanism diagnosis: tools, rule tree, learned and
                                                             LLM policies, resumable batch runs
  injection.py                                               semi-synthetic test: known mechanisms on ordinary days
  test_run.py                                                one-shot pre-registered test run and its rehearsal
  measurement.py                                             recovery, response curve and scale vs placebos
  survival.py                                                the survival table (paper table 1) from the outputs
urban_resilience/core/      shared science types: GridPanel, EventSpec, cell geometry, GCJ-02/WGS-84 (no other imports)
urban_resilience/domain/    agent concepts and ports (messages, steps, tools, subagents; no other project imports)
urban_resilience/application/  AgentLoop (ReAct loop, subagents), StrictEvidenceAuditor, BatchRunner (resumable)
urban_resilience/adapters/  LLM wire format, JSONL session store (redacted), grid cases -> AgentContext
urban_resilience/llm/       LLM client (OpenAI-compatible; key from the environment only), mock and replay clients
urban_resilience/data/      data provider contracts and the local Beijing bundle: the only way pipeline code reads
                            inputs (registry.py, calendar.py, rainfall, panels, static_features.py, text_evidence.py
                            for warning and impact ledgers); converters for public data (gridded rainfall, OSM)
urban_resilience/config.py  project paths
urban_resilience/fileio.py  atomic file writes (downloads, caches, manifest)
prepare_beijing_data.py     command line for every step below
tests/                      unit and integration tests (pytest)
docs/                       architecture and data interface documentation
data/AI_Resilience/         Gaode data registry and source description (the data themselves are git-ignored)
data/beijing_sources/       event registry, holiday calendar, public source catalogues
```

## Data

Gaode mobility data are for internal use: the raw HDF5 files, the `500grid/` extracts and everything under
`outputs/` stay local and are git-ignored. Small registries, event metadata and documentation are versioned. The earlier district-level system (agents,
pipeline, API, district event packages) was removed on 2026-12-11 and can be restored from commit `276667d`; its local
event packages, including git-ignored derived files, are kept in `data/legacy/` (git-ignored).
The 2026 raw OD, warning and waterlogging data stay local; only derived panels and ledgers
(`data/beijing_sources/text/warnings.csv`, `impacts.csv`) are used.

## Commands

```powershell
pip install -r requirements.txt
```

```powershell
python prepare_beijing_data.py download
```

```powershell
python prepare_beijing_data.py build-grid-precip
```

```powershell
python prepare_beijing_data.py build-grid-panel
```

```powershell
python prepare_beijing_data.py build-grid-expanded
```

```powershell
python prepare_beijing_data.py build-grid-targets
```

```powershell
python prepare_beijing_data.py build-grid-features
```

```powershell
python prepare_beijing_data.py evaluate-grid
```

```powershell
python prepare_beijing_data.py evaluate-mechanisms --per-stratum 20
```

```powershell
python prepare_beijing_data.py run-test --rehearsal --offline
```

```powershell
python prepare_beijing_data.py run-test
```

```powershell
python prepare_beijing_data.py measure
```

```powershell
python prepare_beijing_data.py survival-table --run-dir outputs/grid/test_run --measurement outputs/grid/measurement/test
```

- `evaluate-grid` runs hypothesis A on the calibration events.
- `evaluate-mechanisms` runs the semi-synthetic mechanism test with the LLM agent on the calibration events.
- `run-test --rehearsal --offline` runs every step of the test run on the calibration events with an
  offline stand-in for the LLM (no network, no cost); without `--offline` the rehearsal calls the real LLM on small
  samples, a cheap check of the key, endpoint and model before the test run.
- `run-test` is the one-shot test run. Without `--yes` it only prints the test events and the LLM cost
  estimate. It refuses to start with uncommitted changes and refuses to run again once finished; an
  interrupted run resumes, but only with the commit, input hashes, settings and package versions it started
  with. Its `manifest.json` records the code commit, input hashes and the SHA-256 of every output.
- In every LLM comparison a case without an answer counts as a failure of the LLM, never as a missing case: a reply
  that is not one JSON object is rejected (`unparseable_reply`), and a case that still fails after the client's
  retries (network or provider error) is scored as `unresolved_error`. The test run is not closed while such cases
  remain: run `run-test --yes` again later to retry them, or add `--accept-errors` to close it with them counted as
  failures.
- Rainfall is read from the product covering each event's own period (`gridded_hourly_precip.npz` for
  2023-24, `gridded_hourly_precip_<year>.npz` otherwise, found automatically); a step that needs an event's
  rainfall stops with an error when that product is missing instead of treating the event as dry. Rebuilding the
  event registry (`build-grid-targets`) keeps registered events outside the re-screened period.
- `measure` (after the test run; `--rehearsal` for the calibration events) puts recovery, the citywide response curve
  and the coarser levels (2 km, 4 km, district) through the placebo tests. No LLM; exploratory (addendum 13).
- `survival-table` prints the survival table from a run directory and a measurement directory; missing inputs are
  marked pending.

LLM steps read `URBAN_LLM_API_KEY`, `URBAN_LLM_BASE_URL` and `URBAN_LLM_MODEL` from the environment. Never
put a key in a file or a command that is saved.

## Tests

```powershell
python -m pytest -q
```

## Version control

`main` is the only branch and the reference version; the server checks out a `main` commit before the test run.
Pre-registration documents, paper drafts, data and outputs are git-ignored and never committed.

## Limitations

- Four calibration events and six test events; two of the test events show no citywide shock.
- 2026 mobility is the hourly top-10% OD rows (cut-off of 1-5 trips per hour).
- The hour-of-week baseline cannot separate citywide drops of about 25% or less from ordinary day-to-day
  swings.
- The semi-synthetic generator was designed by us, and the metrics were revised after calibration runs on
  it; the test events give new pseudo-events but use the same generator.
- Research prototype; not for emergency decisions.
