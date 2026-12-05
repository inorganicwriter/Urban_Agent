"""Artifact export, plotting, and report rendering for external validation."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from urban_resilience.prediction.provenance import is_synthetic_trained


def render_external_report(
    report: Any,
    meta: Any,
    spatial_df: pd.DataFrame,
    dataset: Optional[Any] = None,
) -> str:
    verified = report.data_kind == "observed" and meta.provenance_status == "verified"
    if verified:
        title = (
            f"# 外部真实事件与移动数据事前验证报告: {report.event_id}"
            if report.input_mode == "ex_ante_forecast"
            else f"# 外部真实事件后报验证报告: {report.event_id}"
        )
    else:
        title = f"# 外部验证演示报告（合成/未验证数据）: {report.event_id}"

    banners = []
    verdict = report.verdicts
    if verdict and verdict.overall_verdict == "FAILED":
        reasons = "\n".join(f">   - {reason}" for reason in verdict.reasons)
        banners.append(
            "> [!CAUTION]\n> ### 外部验证未通过 (QUALITY GATE FAILED)\n"
            "> **外部验证未通过 (VALIDATION FAILED)**：本次验证未达到既定质量门禁标准。"
            "**禁止宣称“真实历史数据高精度闭环完成”**。\n" + reasons
        )
    elif verdict and verdict.overall_verdict == "PASS":
        banners.append("> [!TIP]\n> ### 外部验证全部达标 (QUALITY GATE PASSED)")
    elif verdict:
        reasons = "\n".join(f">   - {reason}" for reason in verdict.reasons)
        banners.append(
            "> [!WARNING]\n> ### 校准/诊断结果 (NOT INDEPENDENT TEST EVIDENCE)\n"
            "> 当前事件不是独立测试事件，不能据此宣称正式验证通过。\n" + reasons
        )

    if not verified:
        fixture_tag = " (FIXTURE / DRY-RUN 验证标记)" if report.data_kind == "fixture" else ""
        banners.append(
            "> [!WARNING]\n"
            f"> ### SYNTHETIC / UNVERIFIED — NOT REAL-WORLD VALIDATION{fixture_tag}\n"
            "> **非真实世界历史观测声明**：本报告基于合成演示数据 (Synthetic Demo) 或未审计测试桩 (Fixture) 生成，"
            "**不代表真实历史观测的泛化性能**。严禁将本报告结论作为真实世界业务闭环或模型实测精度的证明。"
        )
    if report.input_mode == "observed_hindcast":
        if verified:
            banners.append(
                "> [!NOTE]\n> **后报验证 (HINDCAST) 标记**：本验证输入采用了事后实际降雨或气象观测数据作为强迫，"
                "评估的是物理响应机制，而非严格的事前因果预报 (Ex-Ante Forecast)。"
            )
        else:
            banners.append(
                "> [!NOTE]\n> **合成/演示后报模式 (DEMO HINDCAST) 标记**：本验证输入为合成事件序列，"
                "并非真实气象观测；评估仅供管线验证与机制演示，本报告不代表真实世界验证。"
            )
    elif verified:
        banners.append(
            "> [!IMPORTANT]\n> **严格事前因果验证 (EX-ANTE VALIDATION)**：本验证严格依据灾害发生前发布的"
            f"官方气象预警进行因果推演，并与真实观测数据进行盲测比对。提前期来源：{report.forecast_source}。"
        )
    if report.predictability_source == "neutral_fallback":
        banners.append(
            "> [!WARNING]\n> **可预测性特征降级告警 (Predictability Feature Degraded)**: "
            f"当前灾前观测窗口（{report.pre_event_window_hours} 小时）不足 48 小时。"
            "PredictabilityAgent 计算 lag-24 自相关与日间余弦规律性需要至少 48 小时连续观测，"
            "当前已自动启用防御性中性值回退（0.50）。建议接入至少 48 小时（推荐 72 小时）连续灾前观测数据。"
        )

    status = report.predictor_status or {}
    if is_synthetic_trained(status):
        banners.append(
            "> [!WARNING]\n> **合成标签训练警告 (Synthetic Predictor Artifact)**: "
            "当前预测器基于合成模拟器标签训练，绝非基于真实历史灾情数据训练的经验基准模型。"
        )
    elif status.get("summary_metric_source") == "trained_model" and status.get("training_label_source") in (
        "unknown",
        None,
        "none",
        "",
    ):
        banners.append("> [!WARNING]\n> **模型训练溯源警告**: 模型缺少经过验证的训练标签来源。")

    if report.model_input_mobility == "observed_pre_event_extended":
        mobility_statement = "时序活动与弹性特征直接来源于灾前实测（`observed_pre_event`）"
    else:
        mobility_statement = "当前模型移动性输入为合成数据（`synthetic`），不包含真实灾前实测"
    components = ", ".join(f"`{item}`" for item in report.hybrid_components) or "无"
    hybrid = (
        "> [!NOTE]\n> **特征来源与混杂验证说明 (Hybrid Validation Limitation)**: "
        f"{mobility_statement}；空间 OD 流量来源为 `{report.od_source}`，功能混合来源为 "
        f"`{report.feature_sources.get('functional', 'static_urban_context')}`，日/周基准轮廓来源为 "
        f"`{report.profile_source}`。非纯观测/混杂组件: {components}。"
    )

    provenance = dataset.provenance if dataset is not None else {}
    source_name = provenance.get("source_name", "Synthetic Generator / Unverified")
    license_info = provenance.get("license", "CC0-1.0 (Public Domain)")
    retrieved = provenance.get("retrieved_at", provenance.get("accessed_date", "N/A"))
    activity_hash = provenance.get("checksums", {}).get("activity.csv", "N/A")
    hash_display = activity_hash[:16] + "..." if len(activity_hash) > 16 else activity_hash
    missing_hours = int(dataset.hourly_zone_activity.isna().sum().sum()) if dataset is not None else 0
    data_description = "已审计真实历史观测 (Verified Observed)" if verified else "非真实观测 (Synthetic Demo / Fixture)"

    temporal = report.temporal_metrics
    uncertainty = report.uncertainty_metrics
    spatial = report.spatial_metrics
    target = "实测值 (Observed)" if verified else "合成目标值 (Synthetic Target)"
    target_loss = "实测损失率" if verified else "合成损失率"
    target_rank = "实测损失排名" if verified else "合成损失排名"
    target_impact = "实测灾情指数" if verified else "合成灾情指数（未验证）"
    target_peak = "实测峰值损失" if verified else "合成目标峰值损失"
    pred_recovery = f"{temporal.recovery_time_pred:.1f} 小时"
    obs_recovery = f"{temporal.recovery_time_obs:.1f} 小时"
    if temporal.recovery_time_pred_censored:
        pred_recovery = f"窗口内未恢复（≥{temporal.recovery_time_pred:.1f} 小时）"
    if temporal.recovery_time_obs_censored:
        obs_recovery = f"窗口内未恢复（≥{temporal.recovery_time_obs:.1f} 小时）"

    research_summary = report.research_asset_summary
    od_summary = report.od_validation_summary
    od_section = ""
    od_file_line = ""
    if od_summary:
        od_section = f"""
## 5. 观测 OD 后验评估 (Evaluation-Only OD)

仅使用预测完成后的观测 OD 进行评估；参照为灾前最后 24h 的同小时周期，不参与预测输入。

零 OD 单元比例：{od_summary["zero_od_cell_fraction"]:.2%}；零参考流量分区：{od_summary["zero_reference_zone_count"]}。
中位数可能受稀疏性影响，因此同时报告城市流量加权结果。

| 指标 | 区域中位数 | 城市流量加权 |
| :--- | ---: | ---: |
| 事件期 OD 流量变化率 | {od_summary["median_event_flow_change_ratio"]:.2%} | {od_summary["city_event_flow_change_ratio"]:.2%} |
| 恢复期 OD 流量恢复比 | {od_summary["median_recovery_flow_ratio"]:.2%} | {od_summary["city_recovery_flow_ratio"]:.2%} |
| 目的地多样性变化 | {od_summary["median_destination_diversity_change"]:.4f} | - |
| 活跃目的地数量变化 | {od_summary["median_active_destination_change"]:.2f} | - |
| 最后 6h OD 流量恢复比 | {od_summary["median_last_6h_flow_ratio"]:.2%} | - |
"""
        od_file_line = "- `od_validation.csv`"

    verdict_rows = ""
    if verdict:
        table_lines = [
            "| 门禁检验项 | 判定状态 | 门禁标准 | 实际表现 |",
            "| :--- | :---: | :--- | :--- |",
            f"| 数据源真实性与 Provenance 审计 | `{verdict.provenance_verdict}` | observed + verified | `{report.data_kind}` / `{meta.provenance_status}` |",
        ]
        if report.validation_scope == "od_mobility_hindcast":
            table_lines.extend(
                [
                    f"| 完整 OD 覆盖 | `{verdict.coverage_verdict}` | 全窗口真实 OD，禁止重力回退 | `{report.od_source}` |",
                    f"| 数据角色 | `{verdict.role_verdict}` | 仅冻结测试事件可支持正式 PASS | `{report.role}` |",
                ]
            )
        table_lines.extend(
            [
                f"| 基线模型超越检验 | `{verdict.baseline_verdict}` | RMSE 不高于全部基线且技巧分 ≥ 2% | "
                f"RMSE={temporal.rmse:.4f}; 技巧分="
                f"{'N/A' if verdict.baseline_skill is None else format(verdict.baseline_skill, '.2%')} |",
                f"| 空间排序方向 | `{verdict.spatial_verdict}` | 脆弱性与超额损失 Spearman ρ > 0 且 p < 0.10 | "
                + (
                    f"超额 ρ={report.spatial_metrics.spearman_rho_excess:.3f}"
                    if report.spatial_metrics.spearman_rho_excess is not None
                    else f"原始 ρ={report.spatial_metrics.spearman_rho_loss:.3f}（灾前安慰剂窗口不足）"
                )
                + " |",
                f"| 不确定性区间覆盖 | `{verdict.uq_verdict}` | PICP ≥ 80% | {uncertainty.picp_95:.2%} |",
                f"| 冲击振幅误差 | `{verdict.amplitude_verdict}` | 最大损失误差 ≤ 15% | {temporal.max_activity_loss_error:.2%} |",
                f"| 综合门禁结论 | **{verdict.overall_verdict}** | 全部通过 | {verdict.overall_verdict} |",
            ]
        )
        verdict_rows = "\n## 质量门禁与验证判定 (Quality Gate Verdicts)\n\n" + "\n".join(table_lines) + "\n"

    baseline_rows = "\n".join(
        f"| {item.model_name} | {item.rmse:.4f} | {item.mae:.4f} | {item.mape:.2f}% | {item.r2_score:.4f} |"
        for item in report.baseline_comparisons
    )
    spatial_rows = "\n".join(
        f"| {row.zone_id} | {row.zone_name} | {row.predicted_vulnerability:.4f} | "
        f"{row.predicted_vulnerability_rank} | {row.observed_peak_loss:.4f} | {row.observed_loss_rank} | "
        f"{row.observed_impact_score:.4f} |"
        if pd.notna(row.observed_impact_score)
        else f"| {row.zone_id} | {row.zone_name} | {row.predicted_vulnerability:.4f} | "
        f"{row.predicted_vulnerability_rank} | {row.observed_peak_loss:.4f} | {row.observed_loss_rank} | N/A |"
        for row in spatial_df.sort_values("predicted_vulnerability_rank").itertuples()
    )
    feature_labels = {
        "temporal": "时序扰动",
        "flexibility": "弹性冗余",
        "spatial": "空间拓扑",
        "functional": "功能混合",
        "predictability": "可预测性",
        "daily_profiles": "日内基准轮廓",
        "weekly_profiles": "周内基准轮廓",
        "od_flows": "空间 OD 流量",
    }
    feature_lines = "\n".join(
        f"  - `{name}` ({label}): `{report.feature_sources.get(name, 'synthetic')}`"
        for name, label in feature_labels.items()
    )
    impact_line = ""
    if spatial.spearman_rho_impact is not None:
        impact_line = (
            f"\n- 脆弱性评分 vs 目标物理灾情得分 Spearman 秩相关系数: **{spatial.spearman_rho_impact:.4f}** "
            f"(p-value: `{spatial.spearman_pvalue_impact:.4e}`)"
        )
    window = (
        f"{report.pre_event_window_hours} 小时" if report.pre_event_window_hours is not None else "N/A (Synthetic Demo)"
    )
    excess_line = (
        f"**{spatial.spearman_rho_excess:.4f}** (p-value: `{spatial.spearman_pvalue_excess:.4e}`)"
        if spatial.spearman_rho_excess is not None
        else "N/A（灾前安慰剂窗口不足）"
    )
    return f"""{title}

{chr(10).join(banners)}

{hybrid}

### 数据属性与 Provenance 溯源信息
- **城市**: {report.city_name}
- **灾害类型**: {report.hazard_type.upper()}
- **预警来源**: {report.forecast_source}
- **数据属性**: `{report.data_kind}` (`{report.role}`) — **{data_description}**
- **预测器训练来源**: `{status.get("training_label_source", "none")}` (engineering_only={status.get("engineering_only", True)})
- **Provenance 审计状态**: `{meta.provenance_status}`
- **数据来源机构 (Source)**: {source_name}
- **授权协议 (License)**: {license_info}
- **数据抓取/生成时间 (Retrieved At)**: {retrieved}
- **关键文件校验和 (activity.csv SHA-256)**: `{hash_display}`
- **数据覆盖度 (Coverage)**: 时间跨度 {meta.total_hours} 小时，涵盖 {len(spatial_df)} 个空间评估分区 (时序缺失: {missing_hours} 小时, 空间缺失: 0 分区)
- **事件证据记录**: {research_summary.get("event_evidence_count", 0)} 条；定量预警: {research_summary.get("quantitative_forecast_count", 0)} 条；节假日重叠: {research_summary.get("holiday_overlap_count", 0)} 个
- **历史 OSM 状态**: `{research_summary.get("historical_osm_status", "not_applicable")}`
- **辅助上下文覆盖**: 雨水利用 {research_summary.get("rainwater_district_count", 0)} 区；风险图背景 {research_summary.get("flood_risk_background_district_count", 0)} 区
- **输入模式**: `{report.input_mode}`
- **验证范围**: `{report.validation_scope}`
- **逐区逐小时灾害覆盖完整**: `{report.hazard_coverage_complete}`
- **模型移动性输入**: `{report.model_input_mobility}`
- **灾前观测窗口**: {window}
- **汇总指标来源 (Summary Metric Source)**: `{status.get("summary_metric_source", "monte_carlo_physics")}`
- **时序曲线来源 (Curve Metric Source)**: `{status.get("curve_metric_source", "monte_carlo_physics")}`
- **汇总指标区间来源 (Summary Interval Source)**: `{status.get("summary_interval_source", status.get("interval_source", "monte_carlo_quantile"))}`
- **逐小时曲线区间来源 (Curve Interval Source)**: `{status.get("curve_interval_source", "monte_carlo_quantile")}`
- **外部评估时序指标来源 (External Temporal Source)**: `{report.external_temporal_metric_source}`
- **特征来源映射 (Feature Sources)**:
{feature_lines}
- **非纯观测/混杂组件 (Hybrid Components)**: {components}
- **OD 流量来源**: `{report.od_source}`
- **防数据泄漏门禁**: `{report.leakage_guard}`
- **气象提前期**: {meta.lead_time_hours} 小时
- **活动归一化窗口**: {meta.baseline_window_hours} 小时
- **事件历时**: {meta.duration_hours} 小时 (总评估窗口: {meta.total_hours} 小时)

---

{verdict_rows}

## 1. 时序扰动与恢复对比指标 (Temporal Disruption & Recovery)

| 评估指标 | 预测值 | {target} | 绝对误差 |
| :--- | :---: | :---: | :---: |
| 最大活动损失率 | {temporal.max_activity_loss_pred:.2%} | {temporal.max_activity_loss_obs:.2%} | {temporal.max_activity_loss_error:.2%} |
| 峰值冲击发生时刻 | 第 {temporal.peak_loss_hour_pred} 小时 | 第 {temporal.peak_loss_hour_obs} 小时 | {temporal.peak_loss_hour_error} 小时 |
| 恢复时长 (>=95%) | {pred_recovery} | {obs_recovery} | {temporal.recovery_time_error:.1f} 小时（删失时仅为窗口比较） |
| RMSE | - | - | **{temporal.rmse:.4f}** |
| MAE | - | - | **{temporal.mae:.4f}** |
| MAPE | - | - | **{temporal.mape_pct:.2f}%** |
| sMAPE | - | - | **{temporal.smape_pct:.2f}%** |
| R² | - | - | **{temporal.r2_score:.4f}** |

## 2. 空间脆弱性排序与目标灾情相关性 (Spatial Rank Correlation)

- 脆弱性评分 vs {target_peak} Spearman 秩相关系数: **{spatial.spearman_rho_loss:.4f}** (p-value: `{spatial.spearman_pvalue_loss:.4e}`){impact_line}
- 脆弱性评分 vs 超额损失（事件窗口损失减去 {spatial.placebo_windows} 个灾前安慰剂窗口的中位损失）Spearman: {excess_line}

| 分区 ID | 分区名称 | 预测脆弱度 | 预测脆弱排名 | {target_loss} | {target_rank} | {target_impact} |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
{spatial_rows}

## 3. 不确定性量化与校准评估 (Uncertainty Quantification)

| 指标 | 当前验证值 | 参考 |
| :--- | :---: | :--- |
| PICP | **{uncertainty.picp_95:.2%}** | 标称 95%，质量门禁下限 80% |
| MPIW | **{uncertainty.mpiw:.4f}** | 越小越锐利 |
| Winkler | **{uncertainty.winkler_score:.4f}** | 越小越好 |
| ECE | **{uncertainty.ece:.4f}** | 越接近 0 越好 |

## 4. 基线模型对比评估 (Benchmark Model Comparison)

| 算法模型 | RMSE | MAE | MAPE | R² |
| :--- | :---: | :---: | :---: | :---: |
{baseline_rows}

{od_section}

## 6. 生成可视化文件索引

- `plots/temporal_validation.png`
- `plots/spatial_rank_correlation.png`
- `predictions_vs_observed.csv`
- `spatial_validation.csv`
{od_file_line}
- `metrics.json`
"""


def export_external_artifacts(
    event_out_dir: Path,
    plots_dir: Path,
    report: Any,
    meta: Any,
    dataset: Any,
    prediction: Any,
    baseline_preds: Dict[str, np.ndarray],
    spatial_df: pd.DataFrame,
    od_df: Optional[pd.DataFrame] = None,
) -> Dict[str, Path]:
    paths: Dict[str, Path] = {}
    metrics_path = event_out_dir / "metrics.json"
    metrics_path.write_text(json.dumps(report.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")
    paths["metrics_json"] = metrics_path

    hours = np.arange(meta.total_hours)
    base_time = pd.to_datetime(meta.start_time) - pd.Timedelta(hours=meta.event_start_hour)
    pred_df = pd.DataFrame(
        {
            "hour": hours,
            "timestamp": [(base_time + pd.Timedelta(hours=int(hour))).isoformat() for hour in hours],
            "observed_normalized_activity": np.round(dataset.normalized_city_activity[: meta.total_hours], 4),
            "multi_agent_pred_mean": np.round(prediction.predicted_activity[: meta.total_hours], 4),
            "multi_agent_lower_95": np.round(prediction.lower_bound_95[: meta.total_hours], 4),
            "multi_agent_upper_95": np.round(prediction.upper_bound_95[: meta.total_hours], 4),
            "historical_baseline": np.round(baseline_preds["historical"][: meta.total_hours], 4),
            "autoregressive_pred": np.round(baseline_preds["autoregressive"][: meta.total_hours], 4),
            "seasonal_168_pred": np.round(baseline_preds["seasonal_168"][: meta.total_hours], 4),
        }
    )
    prediction_path = event_out_dir / "predictions_vs_observed.csv"
    pred_df.to_csv(prediction_path, index=False)
    paths["predictions_csv"] = prediction_path

    spatial_path = event_out_dir / "spatial_validation.csv"
    spatial_df.to_csv(spatial_path, index=False)
    paths["spatial_csv"] = spatial_path
    if od_df is not None:
        od_path = event_out_dir / "od_validation.csv"
        od_df.to_csv(od_path, index=False)
        paths["od_csv"] = od_path

    temporal_path = plots_dir / "temporal_validation.png"
    fig, ax = plt.subplots(figsize=(12, 6), dpi=150)
    ax.axvspan(meta.event_start_hour, meta.event_start_hour + meta.duration_hours, color="#fed7d8", alpha=0.5)
    ax.fill_between(
        hours, prediction.lower_bound_95, prediction.upper_bound_95, color="#bee3f8", alpha=0.6, label="95% interval"
    )
    ax.plot(hours, dataset.normalized_city_activity[: meta.total_hours], color="#1a202c", label="Observed / target")
    ax.plot(hours, prediction.predicted_activity[: meta.total_hours], color="#2b6cb0", label="Multi-Agent forecast")
    ax.plot(hours, baseline_preds["historical"][: meta.total_hours], "--", color="#718096", label="Historical baseline")
    ax.plot(hours, baseline_preds["autoregressive"][: meta.total_hours], ":", color="#dd6b20", label="AR baseline")
    ax.set_xlabel("Timeline (hours)")
    ax.set_ylabel("Normalized activity")
    ax.set_ylim(bottom=0.0)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower left")
    fig.tight_layout()
    fig.savefig(temporal_path)
    plt.close(fig)
    paths["plot_temporal"] = temporal_path

    spatial_plot_path = plots_dir / "spatial_rank_correlation.png"
    fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
    x = spatial_df["predicted_vulnerability"].to_numpy()
    y = spatial_df["observed_peak_loss"].to_numpy()
    ax.scatter(x, y, color="#2b6cb0", s=65)
    for row in spatial_df.itertuples():
        ax.annotate(row.zone_id, (row.predicted_vulnerability + 0.005, row.observed_peak_loss + 0.005), fontsize=8)
    if len(x) > 1 and np.std(x) > 0:
        slope, intercept = np.polyfit(x, y, 1)
        line_x = np.linspace(min(x) * 0.9, max(x) * 1.1, 50)
        ax.plot(line_x, slope * line_x + intercept, "--", color="#e53e3e")
    ax.set_xlabel("Predicted vulnerability")
    ax.set_ylabel("Observed / target peak loss")
    ax.grid(True, linestyle="--", alpha=0.5)
    fig.tight_layout()
    fig.savefig(spatial_plot_path)
    plt.close(fig)
    paths["plot_spatial"] = spatial_plot_path

    report_path = event_out_dir / "report.md"
    report_path.write_text(render_external_report(report, meta, spatial_df, dataset), encoding="utf-8")
    paths["report_md"] = report_path
    return paths
