import logging
import sys

# Force UTF-8 encoding on Windows console
if sys.platform == "win32":
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from functools import partial
from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from urban_resilience.config import AgentWeightConfig, ProjectPaths, SimulationConfig
from urban_resilience.pipeline import UrbanResiliencePipeline
from urban_resilience.prediction.provenance import (
    get_provenance_warning,
    get_synthetic_warning,
)
from urban_resilience.outputs.report import generate_markdown_report
from urban_resilience.types import HazardType


def _configure_logging():
    """Configures file and stream logging lazily when analysis runs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(ProjectPaths.OUTPUTS_DIR / "resilience_run.log", mode="w", encoding="utf-8"),
        ],
    )


logger = logging.getLogger("CityAnalysis")
console = Console()


ZONE_RECOMMENDATIONS = {
    "SZ_FT_CBD": "高密度商务中心，地下空间复杂。需重点加强车库与地下通道防水防倒灌演练，确保电力与通信连续性。",
    "SZ_NS_TECH": "高新技术产业园区，通勤人流高度密集且时序刚性强。建议实行弹性错峰上下班并强化园区排水保障。",
    "SZ_NS_QH": "滨海低洼新城开发区，易受沿海强降雨及风暴潮浸润。需重点防护地下交通枢纽与综合管廊，保障应急物资通道。",
    "SZ_NS_SK": "沿海低标高港口生活片区，易受风暴潮顶托与局部内涝影响。需密切监控海水倒灌与滨海大道积水情况，加固防汛挡板。",
    "SZ_LH_COMM": "老旧城区地势偏低，排水系统负荷高，商业客流密集。建议在灾前前置部署大型移动抽排泵车，并关闭低洼地下商场与下沉通道。",
    "SZ_BA_CTR": "宝安中心城区，人口密度大且临海地势平缓。需加强雨水泵站巡检及内涝易发点值守。",
    "SZ_LG_BT": "信息通信产业聚集区，内陆较高地势但人车流量大。需防范局部边坡地质风险与关键制造基地供电稳定。",
    "SZ_LH_RES": "高铁枢纽与高密度居住生活区，跨区通勤潮汐特征显著。建议及时发布交通疏导信息，开展错峰出行与枢纽人员分流。",
    "SZ_YT_PORT": "深水港区与临港物流枢纽，对外交通通道单一。需防范台风期岸桥作业安全与疏港公路瓶颈拥堵。",
    "SZ_GM_SCI": "科学城高新研发组团，地处内陆高地。关注科研实验基地供电水韧性与周边新建路网截排水系统。",
    "SZ_PS_IND": "生物医药与新能源制造基地，路网密度较低。建议加强园区危化品库区防洪巡查与关键企业供应链通道保畅。",
    "SZ_DP_ECO": "处于沿海末端走廊，路网属于单一通道结构（空间冗余低），且受沿海风暴潮强迫显著。建议灾前提前组织沿海游客与居民撤离，并备勤水上应急救援。",
}


def run_shenzhen_full_analysis():
    """Runs the complete anticipatory resilience evaluation on the Shenzhen Metropolitan Area."""
    _configure_logging()
    console.print(Panel.fit("[bold cyan]Urban Resilience Anticipatory Multi-Agent Analysis: SHENZHEN[/bold cyan]"))

    # Disaster simulation scenario parameters (Single source of truth)
    hazard_type = HazardType.RAIN_STORM
    event_start_hour = 24
    event_duration_hours = 18
    peak_intensity = 0.88
    total_hours = 96
    event_lead_time_hours = 12
    monte_carlo_samples = 300
    recovery_threshold_ratio = 0.95
    random_seed = 42

    sim_cfg = SimulationConfig(
        total_hours=total_hours,
        event_lead_time_hours=event_lead_time_hours,
        event_start_hour=event_start_hour,
        event_duration_hours=event_duration_hours,
        peak_intensity=peak_intensity,
        monte_carlo_samples=monte_carlo_samples,
        recovery_threshold_ratio=recovery_threshold_ratio,
        random_seed=random_seed,
    )

    weight_cfg = AgentWeightConfig(
        temporal_redundancy=0.20,
        intraday_flexibility=0.20,
        predictability=0.15,
        spatial_redundancy=0.25,
        functional_mix=0.20,
    )

    pipeline = UrbanResiliencePipeline(
        city_name="Shenzhen Metropolitan Area",
        sim_config=sim_cfg,
        weight_config=weight_cfg,
    )

    # Execute full pipeline with single-source scenario parameters
    results = pipeline.run_full_pipeline(
        hazard_type=hazard_type,
        event_start_hour=event_start_hour,
        duration_hours=event_duration_hours,
        peak_intensity=peak_intensity,
    )

    prediction = results["prediction"]
    outlook = results["spatial_outlook"]
    validation = results["validation_result"]
    indicators = results["key_indicators"]
    plots = results["plot_paths"]

    # ---------------------------------------------------------
    # PRINT RESULTS TO CONSOLE
    # ---------------------------------------------------------
    console.print("\n[bold green][SUCCESS] FULL PIPELINE EXECUTION COMPLETE[/bold green]\n")

    # 1. Summary Indicator Table
    t_ind = Table(title="[bold blue]Key Anticipatory Disruption & Recovery Indicators[/bold blue]")
    t_ind.add_column("Indicator", style="cyan", justify="left")
    t_ind.add_column("Predicted Value", style="bold yellow", justify="right")
    for k, v in indicators.items():
        t_ind.add_row(k, v)
    prov = getattr(prediction, "provenance", None)
    if prov:
        synth_warn = get_synthetic_warning(prov)
        prov_warn = get_provenance_warning(prov)
        t_ind.add_row("Summary Metric Source", prov.summary_metric_source)
        t_ind.add_row("Curve Source", prov.curve_source)
        t_ind.add_row("Curve Metric Source", getattr(prov, "curve_metric_source", "monte_carlo_physics"))
        t_ind.add_row("Model Status", prov.model_status)
        t_ind.add_row("Summary Interval Source", prov.summary_interval_source)
        t_ind.add_row("Curve Interval Source", prov.curve_interval_source)
        t_ind.add_row("Training Label Source", str(prov.training_label_source or "none"))
        t_ind.add_row("Engineering Only", str(bool(prov.engineering_only)))
        t_ind.add_row("Training Event IDs", ", ".join(prov.training_event_ids) if prov.training_event_ids else "None")
        if synth_warn:
            t_ind.add_row("[yellow]Synthetic Warning[/yellow]", f"[bold yellow]{synth_warn}[/bold yellow]")
        elif prov_warn:
            t_ind.add_row("[red]Provenance Warning[/red]", f"[bold red]{prov_warn}[/bold red]")
    console.print(t_ind)

    # 2. Spatial Priority Ranking Table
    t_rank = Table(title="[bold red]Spatial Vulnerability Outlook & Emergency Priority Ranking[/bold red]")
    t_rank.add_column("Rank", style="bold magenta", justify="center")
    t_rank.add_column("Zone ID", style="cyan")
    t_rank.add_column("Zone Name", style="white")
    t_rank.add_column("Vulnerability Score", style="bold yellow", justify="right")
    t_rank.add_column("Composite Resilience", style="green", justify="right")
    t_rank.add_column("Primary Vulnerability Driver", style="red")

    for z in outlook.zone_rankings:
        t_rank.add_row(
            str(z.vulnerability_rank),
            z.zone_id,
            z.zone_name,
            f"{z.vulnerability_score:.3f}",
            f"{z.composite_resilience_index:.3f}",
            z.primary_vulnerability_driver,
        )
    console.print(t_rank)

    # 3. Baseline Comparison Table
    t_base = Table(
        title="[bold green]Internal Synthetic Consistency: Baseline Comparison[/bold green]",
        caption="Reference curves are simulated with the model's own functional form; not empirical accuracy.",
    )
    t_base.add_column("Model / Algorithm", style="cyan")
    t_base.add_column("RMSE", justify="right")
    t_base.add_column("MAE", justify="right")
    t_base.add_column("MAPE (%)", justify="right")
    t_base.add_column("R^2 Score", justify="right", style="bold")

    for b in validation.baseline_comparisons:
        is_ours = "Proposed" in b.model_name
        style = "bold green" if is_ours else "white"
        t_base.add_row(
            f"[{style}]{b.model_name}[/{style}]",
            f"[{style}]{b.rmse:.4f}[/{style}]",
            f"[{style}]{b.mae:.4f}[/{style}]",
            f"[{style}]{b.mape:.2f}%[/{style}]",
            f"[{style}]{b.r2_score:.4f}[/{style}]",
        )
    console.print(t_base)

    # 4. Agent Ablation Study Table
    t_abl = Table(title="[bold yellow]Agent Ablation vs Synthetic Reference (Internal Sensitivity Only)[/bold yellow]")
    t_abl.add_column("Ablation Configuration", style="cyan")
    t_abl.add_column("RMSE", justify="right")
    t_abl.add_column("MAE", justify="right")
    t_abl.add_column("Delta RMSE (%)", justify="right", style="bold red")

    for name, metrics in validation.ablation_results.items():
        t_abl.add_row(
            name,
            f"{metrics['rmse']:.4f}",
            f"{metrics['mae']:.4f}",
            f"{metrics['delta_rmse_pct']:+.2f}%",
        )
    console.print(t_abl)

    # 5. Uncertainty Calibration
    calib = validation.calibration
    console.print(
        Panel(
            f"[bold]Internal Interval Coverage vs Synthetic Reference (95% CI):[/bold]\n"
            f"- Coverage vs Simulated Reference (PICP): [bold cyan]{calib.picp_95 * 100:.1f}%[/bold cyan] (Target: 95.0%)\n"
            f"- Mean Prediction Interval Width (MPIW): [bold cyan]{calib.mpiw:.4f}[/bold cyan]\n"
            f"- Winkler Interval Score: [bold cyan]{calib.interval_score:.4f}[/bold cyan]\n"
            f"- Expected Calibration Error (ECE): [bold cyan]{calib.ece:.4f}[/bold cyan]",
            title="[bold blue]Uncertainty Calibration[/bold blue]",
        )
    )

    # 6. Generated Graphics
    console.print("\n[bold green]Generated High-Resolution Visualizations:[/bold green]")
    for name, p in plots.items():
        console.print(f"  - {name.upper()}: [cyan]{p}[/cyan]")

    # Export a comprehensive Markdown report to reports/
    report_path = ProjectPaths.REPORTS_DIR / "shenzhen_resilience_report.md"
    resolved = getattr(pipeline, "resolved_config", sim_cfg)
    scenario_info = {
        "hazard": "合成极端暴雨情景",
        "duration_hours": resolved.event_duration_hours,
        "peak_intensity": resolved.peak_intensity,
        "event_start_hour": resolved.event_start_hour,
    }
    _generate_markdown_report(report_path, prediction, outlook, validation, indicators, scenario=scenario_info)
    console.print(f"\n[bold yellow]Executive Analytical Report exported to:[/bold yellow] [cyan]{report_path}[/cyan]\n")

    return results


# Shenzhen fixture report: shared generator plus this fixture's zone-specific recommendations.
_generate_markdown_report = partial(
    generate_markdown_report, city_name="Shenzhen", zone_recommendations=ZONE_RECOMMENDATIONS
)


if __name__ == "__main__":
    run_shenzhen_full_analysis()
