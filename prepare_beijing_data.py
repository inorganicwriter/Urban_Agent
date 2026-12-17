"""Command line of the grid pipeline: public-data downloads, panel/target/feature builds, evaluation, the one-shot
test run and the post-run analyses. Internal Gaode mobility files are read in place and never copied or uploaded.

Typical order: download -> build-grid-precip -> build-grid-panel -> build-grid-targets -> build-grid-features ->
evaluate-grid -> run-test (once) -> measure -> survival-table.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any
import urllib.parse
import urllib.request

ROOT = Path(__file__).resolve().parent
RAW = ROOT / "data" / "beijing_sources" / "raw"
STATUS = ROOT / "data" / "beijing_sources" / "download_status.json"
USER_AGENT = "UrbanResilienceResearch/1.0"


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def update_status(item: str, status: str, detail: Any = None) -> None:
    current = read_json(STATUS) if STATUS.exists() else {}
    current[item] = {
        "status": status,
        "detail": detail,
        "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    write_json(STATUS, current)


def download(url: str, target: Path, timeout: int = 240, minimum_size: int = 1) -> None:
    """Downloads ``url`` to ``target`` atomically: the bytes go to a temporary file that replaces ``target`` only when
    complete (and as long as the server's Content-Length, when sent), so an interrupted download is never mistaken for
    a finished one."""
    from urban_resilience.fileio import atomic_path

    if target.exists() and target.stat().st_size >= minimum_size:
        print(f"Using existing {target}")
        return
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with atomic_path(target) as tmp:
        with urllib.request.urlopen(request, timeout=timeout) as response, tmp.open("wb") as stream:
            expected = response.headers.get("Content-Length")
            while chunk := response.read(8 * 1024 * 1024):
                stream.write(chunk)
        size = tmp.stat().st_size
        if expected is not None and expected.isdigit() and size != int(expected):
            raise OSError(f"Incomplete download of {url}: {size} of {expected} bytes")
        if size < minimum_size:
            raise OSError(f"Download of {url} is too small: {size} bytes (expected at least {minimum_size})")
    print(f"Downloaded {target} ({target.stat().st_size} bytes)")


def download_worldpop() -> None:
    base = "https://data.worldpop.org/GIS/Population/Global_2015_2030/R2025A"
    for year in (2023, 2024):
        url = f"{base}/{year}/CHN/v1/100m/constrained/chn_pop_{year}_CN_100m_R2025A_v1.tif"
        download(url, RAW / f"worldpop_chn_{year}_100m.tif", timeout=600, minimum_size=800_000_000)


def download_dem() -> None:
    for lat in (39, 40, 41):
        for lon in (115, 116, 117):
            name = f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM.tif"
            url = (
                "https://copernicus-dem-30m.s3.amazonaws.com/"
                f"Copernicus_DSM_COG_10_N{lat:02d}_00_E{lon:03d}_00_DEM/{name}"
            )
            download(url, RAW / "dem" / name, timeout=240)


def download_osm_pbf() -> None:
    from urban_resilience.data.osm_pbf import convert_geofabrik_beijing_pbf

    download(
        "https://download.geofabrik.de/asia/china/beijing-latest.osm.pbf",
        RAW / "beijing_geofabrik.osm.pbf",
        timeout=600,
        minimum_size=1_000_000,
    )
    convert_geofabrik_beijing_pbf()


def run_download() -> None:
    stages = {
        "worldpop": download_worldpop,
        "osm_pbf": download_osm_pbf,
        "dem": download_dem,
    }
    for name, function in stages.items():
        try:
            function()
            update_status(name, "completed")
        except Exception as exc:
            update_status(name, "failed", str(exc))
            print(f"FAILED {name}: {exc}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=[
            "download",
            "build-grid-panel",
            "build-grid-expanded",
            "build-grid-precip",
            "build-grid-targets",
            "build-grid-features",
            "evaluate-grid",
            "evaluate-mechanisms",
            "run-test",
            "measure",
            "survival-table",
        ],
    )
    parser.add_argument(
        "--per-stratum", type=int, default=None, help="evaluate-mechanisms: cases per host event x truth"
    )
    parser.add_argument(
        "--rehearsal",
        action="store_true",
        help="run-test / measure: use the calibration events instead of the test ones",
    )
    parser.add_argument("--offline", action="store_true", help="run-test --rehearsal: scripted stand-in, no LLM calls")
    parser.add_argument("--yes", action="store_true", help="run-test: start the one-shot test run after the estimate")
    parser.add_argument("--areas", type=int, default=None, help="run-test: areas for the memory comparison")
    parser.add_argument(
        "--no-exploratory", action="store_true", help="run-test: skip the exploratory arms of addendum 12"
    )
    parser.add_argument(
        "--accept-errors",
        action="store_true",
        help="run-test: close the run although some LLM cases still failed after retries (counted as LLM failures)",
    )
    parser.add_argument("--run-dir", default=None, help="survival-table: test-run or rehearsal output directory")
    parser.add_argument("--measurement", default=None, help="survival-table: measurement output directory")
    args = parser.parse_args()
    if args.command == "download":
        run_download()
    if args.command == "build-grid-expanded":
        from urban_resilience.grid.expanded import build_beijing_expanded_panel

        meta = build_beijing_expanded_panel()
        print(
            f"Expanded panel: units by scale {meta['units_by_scale']}, valid hours {meta['valid_hours']}, "
            f"imputed cell-steps {meta['imputed_cell_steps']}, invalid cell-steps {meta['invalid_cell_steps']}"
        )
    if args.command == "build-grid-precip":
        from urban_resilience.data.gridded_precip import download_gridded_precip

        print(f"Wrote {download_gridded_precip()}")
    if args.command == "evaluate-grid":
        from urban_resilience.grid.evaluation import GRID, calibration_config, evaluate

        result = evaluate(calibration_config(panel="1000m"), GRID / "evaluation" / "calibration")
        from urban_resilience.grid.evaluation import _feature_context, combined_placebo_test, placebo_benchmark
        import json as _json

        ctx = _feature_context("1000m")
        benchmarks = [placebo_benchmark(e, "1000m", "cumulative_loss", "lightgbm", ctx) for e in result["eval_events"]]
        placebo_result = {"benchmarks": benchmarks, "combined": combined_placebo_test(benchmarks)}
        (GRID / "evaluation" / "calibration" / "placebo_benchmark.json").write_text(
            _json.dumps(placebo_result, indent=2, default=float), encoding="utf-8"
        )
        print(f"Placebo-benchmarked H-A1 (lightgbm, excess_cumulative_loss, 1000m): {placebo_result['combined']}")
        for label, test in result["tests"].items():
            print(
                f"{label}: delta_rho={test['mean_delta_rho']:+.3f} CI=[{test['ci95'][0]:+.3f}, {test['ci95'][1]:+.3f}] "
                f"p_holm={test['p_holm']:.3f} -> {test['decision']}{' (primary)' if test['primary'] else ''}"
            )
    if args.command == "evaluate-mechanisms":
        # E3 semi-synthetic test with the LLM agent; needs URBAN_LLM_API_KEY (and URBAN_LLM_BASE_URL/MODEL) set
        from urban_resilience.config import ProjectPaths
        from urban_resilience.data import default_beijing_bundle
        from urban_resilience.grid.injection import run_llm_semi_synthetic
        from urban_resilience.llm.client import EnvironmentConfiguredLLMClient

        root = ProjectPaths.OUTPUTS_DIR / "grid" / "evaluation" / "calibration"
        calib_ids = default_beijing_bundle().calibration_event_ids()
        report = run_llm_semi_synthetic(
            calib_ids,
            lambda: EnvironmentConfiguredLLMClient(default_model="deepseek-chat"),
            root / "synthetic_llm",
            root / "synthetic",
            scale_m=1000,
            per_stratum=args.per_stratum or 20,
        )
        for name, s in report["policies"].items():
            print(
                f"{name}: macro_f1={s['macro_f1']:.3f} accuracy={s['accuracy']:.3f} false_alarm={s['false_alarm_rate']:.3f}"
            )
        print("LLM vs learned:", report["primary_llm_vs_learned"])
    if args.command == "run-test":
        # one-shot pre-registered test run (or its rehearsal); the API key is read from URBAN_LLM_API_KEY only
        import json as _json
        import os
        from urban_resilience.grid.test_run import ScriptedRuleClient, run_test
        from urban_resilience.llm.client import EnvironmentConfiguredLLMClient

        if args.offline and not args.rehearsal:
            parser.error("--offline is only allowed with --rehearsal")
        if args.offline:
            make_client, label = ScriptedRuleClient, "scripted-rule-client (offline)"
        else:
            make_client = lambda: EnvironmentConfiguredLLMClient(default_model="deepseek-chat")  # noqa: E731
            label = os.environ.get("URBAN_LLM_MODEL", "deepseek-chat")
        result = run_test(
            make_client,
            rehearsal=args.rehearsal,
            confirm=args.yes,
            per_stratum=args.per_stratum,
            memory_areas=args.areas,
            model_label=label,
            exploratory=not args.no_exploratory,
            accept_errors=args.accept_errors,
        )
        if result.get("status") == "not_started":
            print("Test events:", ", ".join(result["events"]))
            print("LLM estimate:", result["estimate"])
            print("Re-run with --yes to start the one-shot test run.")
        else:
            print(
                _json.dumps(
                    {k: result[k] for k in ("status", "mode", "events", "started_at", "finished_at") if k in result},
                    indent=2,
                    ensure_ascii=False,
                )
            )
    if args.command == "measure":
        # exploratory (addendum 13): recovery, response curve and scale against placebos; no LLM
        from urban_resilience.grid.measurement import MEASUREMENT_DIR, run_measurement, survival_by_level
        from urban_resilience.grid.test_run import CALIBRATION_EVENTS, test_event_ids

        events = list(CALIBRATION_EVENTS) if args.rehearsal else test_event_ids()
        out = MEASUREMENT_DIR / ("calibration" if args.rehearsal else "test")
        report = run_measurement(events, out)
        print(survival_by_level(report).to_string(index=False))
        print(f"Wrote {out}")
    if args.command == "survival-table":
        from urban_resilience.grid.survival import build_survival_table, to_markdown

        rows = build_survival_table(args.run_dir, args.measurement)
        print(to_markdown(rows))
    if args.command == "build-grid-features":
        from urban_resilience.grid.features import run_phase3

        for key, item in run_phase3().items():
            print(f"{key}: {item['units']} units, cutoff {item['cutoff']}")
    if args.command == "build-grid-targets":
        from urban_resilience.grid.targets import run_phase2

        for key, summary in run_phase2().items():
            placebo = summary["placebo"]
            print(
                f"{key}: {summary['identifiable_units']}/{summary['units']} units, "
                f"city peak deficit {summary['city_peak_deficit']:.3f}, placebo {placebo.get('status')}"
            )
    if args.command == "build-grid-panel":
        from urban_resilience.grid.build import build_beijing_grid_panels

        report = build_beijing_grid_panels()
        for name, summary in report["panels"].items():
            print(f"{name}: {summary['units']} units, {summary['valid_hours']}/{summary['hours']} valid hours")
        if "od_500m" in report:
            print(f"od_500m: {report['od_500m']['pairs']} pairs, {report['od_500m']['hours']} hours")


if __name__ == "__main__":
    main()
