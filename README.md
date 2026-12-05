# Urban Resilience at Grid Scale (Beijing)

Research code for measuring, diagnosing and anticipating how small areas of Beijing (500 m cells and 2 km
blocks) respond to rainstorms, using Gaode hourly inflow and OD mobility. For each area and event the
question is: how much activity is lost, why (which resilience mechanism dominated), whether demand moves
elsewhere or comes back later, and how confident the answer is.

The evaluation is pre-registered (`docs/preregistration_grid_v1.md`). All results so far come from four
calibration events; the plan is frozen (addendum 10) until the test-period data arrive.

## Where things stand

| Question | Experiment | Calibration result |
|---|---|---|
| Can the response be measured beyond ordinary-day noise? | E1, placebo days | Loss depth in 3 of 4 events; loss beyond the citywide movement only in 2024-05-24/25 |
| Do pre-event mobility rhythms predict the response? | H-A / E2 | Not supported against placebo days (Fisher p = 0.99) |
| Can the dominant mechanism be identified? | E3, semi-synthetic | Fixed rules macro-F1 0.51; learned classifier 0.66 (31% false alarms) |
| Does an LLM agent add to the learned classifier? | E3 with the agent | Inconclusive: −0.053 (95% CI −0.127 to +0.012); far fewer false alarms (5% vs 39%) |

Details and the reasoning behind every change are in `docs/resilience_framework.md` (progress log).

## Layout

```text
urban_resilience/grid/      the grid-level research code
  panel.py, build.py, expanded.py, od.py, cells.py, crs.py   mobility panels (500 m, 1 km, 2 km, OD)
  events.py, targets.py, baseline.py, response.py            event screening, counterfactual baseline, labels,
                                                             placebo tests, net beyond-city 4R metrics
  features.py, static_features.py, osm_features.py,          pre-event features (leakage-guarded) and built
  euluc_features.py                                          environment (OSM, EULUC-China 2.0)
  evaluation.py                                              hypothesis A (placebo-benchmarked)
  redistribution.py                                          OD demand redistribution (descriptive)
  agentic.py                                                 hard-unit triage controllers (secondary H-B check)
  mechanism_agent.py                                         mechanism diagnosis: tools, rule tree, learned and
                                                             LLM policies, resumable batch runs
  injection.py                                               semi-synthetic test: known mechanisms on ordinary days
  text_evidence.py                                           warning texts and impact records for the agent
  test_run.py                                                one-shot pre-registered test run and its rehearsal
urban_resilience/llm/       LLM client (OpenAI-compatible; key from the environment only)
urban_resilience/...        the legacy district-level system (see docs/district_system.md)
prepare_beijing_data.py     command line for every step below
tests/                      unit and integration tests (pytest)
docs/                       framework, pre-registration, design notes
data/beijing_requests/      the data request (what is still needed and in which format)
```

## Data

Gaode mobility data are for internal use: the raw HDF5 files, the `500grid/` extracts and everything under
`outputs/` stay local and are git-ignored. Small registries, event metadata and documentation are versioned.
Still missing (see `data/beijing_requests/data_request_spec.md`): test-period mobility, the weather-warning
ledger and the waterlogging / road-closure / transit-stoppage ledger. When they arrive, the two ledgers go to
`data/beijing_sources/text/warnings.csv` and `impacts.csv` and are read automatically.

## Commands

```powershell
pip install -r requirements.txt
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

- `evaluate-grid` runs hypothesis A on the calibration events.
- `evaluate-mechanisms` runs the semi-synthetic mechanism test with the LLM agent on the calibration events.
- `run-test --rehearsal --offline` runs every step of the test run on the calibration events with an
  offline stand-in for the LLM (no network, no cost).
- `run-test` is the one-shot test run. Without `--yes` it only prints the test events and the LLM cost
  estimate. It refuses to start with uncommitted changes and refuses to run again once finished; an
  interrupted run resumes. Its `manifest.json` records the code commit, input hashes and the SHA-256 of
  every output.

LLM steps read `URBAN_LLM_API_KEY`, `URBAN_LLM_BASE_URL` and `URBAN_LLM_MODEL` from the environment. Never
put a key in a file or a command that is saved.

## Tests

```powershell
python -m pytest -q
```

## Version control

The repository history was re-initialised on 2026-12-04 with a single initial commit. Commit ids quoted in
the pre-registration before that date refer to the earlier history, which was not kept; see the note in
`docs/preregistration_grid_v1.md`.

## Limitations

- Four calibration events, only one with a clear citywide drop; mechanisms specific to an area are rare.
- The hour-of-week baseline cannot separate citywide drops of about 25% or less from ordinary day-to-day
  swings.
- The semi-synthetic generator was designed by us, and the metrics were revised after calibration runs on
  it; the test events give new pseudo-events but use the same generator.
- Research prototype; not for emergency decisions.
