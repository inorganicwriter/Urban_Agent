"""Runs the complete Beijing research-city scenario analysis."""

from __future__ import annotations

import argparse
from datetime import datetime
import json
import logging
import os
import sys

from rich.console import Console
from rich.table import Table

from urban_resilience.config import ProjectPaths, SimulationConfig
from urban_resilience.data.city_registry import beijing_default_settings
from urban_resilience.llm.client import get_llm_client
from urban_resilience.outputs.report import generate_markdown_report
from urban_resilience.pipeline import UrbanResiliencePipeline
from urban_resilience.types import HazardType
from urban_resilience.validation.sensitivity import run_sensitivity_analysis, summarize_sensitivity

console = Console()


def run_beijing_analysis(orchestration_mode: str = "deterministic", monte_carlo_samples: int = 200) -> dict:
    output_dir = ProjectPaths.OUTPUTS_DIR / "beijing"
    output_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(output_dir / "beijing_run.log", mode="w", encoding="utf-8"),
        ],
    )
    llm_client = None
    if orchestration_mode == "llm_hybrid":
        if os.environ.get("URBAN_LLM_MODE", "").strip().lower() in ("mock", "test"):
            llm_client = get_llm_client(mode="mock")
        else:
            if not os.environ.get("URBAN_LLM_API_KEY", "").strip():
                raise ValueError("URBAN_LLM_API_KEY is required for Beijing llm_hybrid analysis.")
            llm_client = get_llm_client(mode="env")

    defaults = beijing_default_settings()
    sim_config = SimulationConfig(
        total_hours=defaults["total_hours"],
        event_start_hour=defaults["event_start_hour"],
        event_duration_hours=defaults["duration_hours"],
        start_datetime=datetime.fromisoformat(defaults["start_datetime"]),
        monte_carlo_samples=monte_carlo_samples,
    )
    pipeline = UrbanResiliencePipeline(
        city_name="Beijing",
        sim_config=sim_config,
        output_dir=output_dir,
        orchestration_mode=orchestration_mode,
        llm_client=llm_client,
    )
    results = pipeline.run_full_pipeline(
        hazard_type=HazardType.RAIN_STORM,
        output_manifest_path=output_dir / "manifest.json",
    )
    sensitivity = run_sensitivity_analysis(
        pipeline.urban_context,
        pipeline.mobility_network,
        pipeline.domain_evidences,
        pipeline.event_context,
        sim_config=pipeline.resolved_config,
        weights=pipeline.weight_config,
    )
    sensitivity.to_csv(output_dir / "sensitivity_one_at_a_time.csv", index=False)
    sensitivity_summary = summarize_sensitivity(sensitivity)
    sensitivity_summary.to_csv(output_dir / "sensitivity_summary.csv", index=False)
    results["sensitivity_summary"] = sensitivity_summary
    scenario = {
        "hazard": "合成极端暴雨情景（非历史灾害回放）",
        "duration_hours": pipeline.resolved_config.event_duration_hours,
        "peak_intensity": pipeline.resolved_config.peak_intensity,
        "event_start_hour": pipeline.resolved_config.event_start_hour,
    }
    quality_path = ProjectPaths.DATA_DIR / "beijing_context" / "source_quality.json"
    missing_districts = json.loads(quality_path.read_text(encoding="utf-8")).get("osm_zero_poi_districts", [])
    gdp_path = ProjectPaths.DATA_DIR / "beijing_sources" / "gdp_2023.json"
    gdp_summary = json.loads(gdp_path.read_text(encoding="utf-8"))["summary"]
    official_gdp_count = gdp_summary["official_document_districts"]
    secondary_gdp_count = gdp_summary["secondary_unverified_districts"]
    gdp_note = f"GDP 官方记录覆盖 {official_gdp_count} 区"
    if secondary_gdp_count:
        gdp_note += f"，其余 {secondary_gdp_count} 区按字段保留待复核状态"
    coverage_note = (
        f"外围 OSM 覆盖缺口涉及 {', '.join(missing_districts)}"
        if missing_districts
        else "外围四区均有 OSM 记录，但仍为覆盖有限的当前快照"
    )
    input_note = (
        "使用北京真实 500m 网格 top10p 流入与 top30k OD 的灾前观测（均非全量城市样本），"
        "主实证事件限定在 OD 截止日 2024-05-31 之前，之后事件仅作工程诊断；"
        "按正式区边界面积权重聚合至 16 区；"
        f"WorldPop 为模型估算，OSM 为当前覆盖有限数据，{coverage_note}；"
        "灾害为合成情景，不代表历史事件；移动性单位、时区、坐标系和缺测排除规则已核验；"
        "官方预警、定量阈值及CMA GRAPES历史模式预报已注册，NOAA 仅覆盖机场单站；逐站雨量、精确起报批次、区级实测排水和完整灾情仍需补充；"
        f"{gdp_note}；内部验证不构成真实历史精度证据。"
    )
    research_assets = pipeline.urban_context.research_assets
    input_note += (
        f"水务年鉴雨水利用记录覆盖 {len(research_assets.get('rainwater_utilization', {}))} 区，"
        f"区级风险图背景覆盖 {len(research_assets.get('flood_risk_background', {}))} 区；"
        "两者均不作为实测排水能力或单次事件灾情。"
    )
    report_path = output_dir / "beijing_resilience_report.md"
    generate_markdown_report(
        report_path,
        results["prediction"],
        results["spatial_outlook"],
        results["validation_result"],
        results["key_indicators"],
        scenario=scenario,
        city_name="Beijing",
        input_note=input_note,
    )

    table = Table(title="Beijing Anticipatory Resilience Analysis")
    table.add_column("Indicator")
    table.add_column("Value", justify="right")
    for key, value in results["key_indicators"].items():
        table.add_row(key, value)
    table.add_row("Zones", str(len(results["spatial_outlook"].zone_rankings)))
    table.add_row("Model Status", results["prediction"].provenance.model_status)
    table.add_row("Orchestration", orchestration_mode)
    console.print(table)
    console.print(f"Report: {report_path}")
    console.print(f"Manifest: {output_dir / 'manifest.json'}")
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Beijing real-mobility multi-agent scenario analysis.")
    parser.add_argument("--orchestration-mode", choices=["deterministic", "llm_hybrid"], default="deterministic")
    parser.add_argument("--mc-samples", type=int, default=200)
    parser.add_argument("--json-output", action="store_true")
    args = parser.parse_args()
    if args.mc_samples < 1:
        parser.error("--mc-samples must be >= 1")
    try:
        results = run_beijing_analysis(args.orchestration_mode, args.mc_samples)
    except Exception as exc:
        logging.getLogger(__name__).error("Beijing analysis failed: %s", exc, exc_info=True)
        print(f"Beijing analysis failed: {exc}", file=sys.stderr)
        return 1
    if args.json_output:
        print(
            json.dumps(
                {
                    "city": "Beijing",
                    "orchestration_mode": args.orchestration_mode,
                    "indicators": results["key_indicators"],
                    "top_vulnerable_zones": results["spatial_outlook"].vulnerable_areas,
                    "prediction_provenance": results["prediction"].provenance.to_dict(),
                    "input_provenance": results["manifest"].metadata.get("mobility_provenance", {}),
                    "report": str(ProjectPaths.OUTPUTS_DIR / "beijing" / "beijing_resilience_report.md"),
                    "manifest": str(ProjectPaths.OUTPUTS_DIR / "beijing" / "manifest.json"),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
