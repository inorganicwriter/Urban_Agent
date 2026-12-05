"""Markdown analytical report shared by the Beijing and fixture analysis scripts."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional

from urban_resilience.prediction.provenance import get_provenance_warning, get_synthetic_warning


def generate_markdown_report(
    path: Path,
    pred,
    outlook,
    val,
    indicators,
    scenario: Optional[Dict[str, Any]] = None,
    city_name: str = "Beijing",
    input_note: Optional[str] = None,
    zone_recommendations: Optional[Dict[str, str]] = None,
):
    """Writes a formal markdown analytical report."""
    if scenario:
        hazard_desc = scenario.get("hazard", "极端气象扰动")
        dur_desc = scenario.get("duration_hours")
        peak_desc = scenario.get("peak_intensity")
        if dur_desc is not None and peak_desc is not None:
            scenario_desc = f"{dur_desc}小时持续冲击，峰值强迫 {peak_desc}"
        elif dur_desc is not None:
            scenario_desc = f"{dur_desc}小时持续冲击"
        else:
            scenario_desc = "情景参数部分提供"
    else:
        hazard_desc = "极端气象扰动"
        scenario_desc = "情景参数未显式提供（以运行配置为准）"

    prov = getattr(pred, "provenance", None)
    synth_warn = get_synthetic_warning(prov)
    prov_warn = get_provenance_warning(prov)
    warning_banner = ""
    if synth_warn:
        warning_banner = f"> [!WARNING]\n> **合成预测器产物警告**: {synth_warn}\n\n"
    elif prov_warn:
        warning_banner = f"> [!WARNING]\n> **模型训练溯源警告**: {prov_warn}\n\n"

    source_note = input_note or "本报告使用合成城市、移动性和灾害情景；内部指标仅用于工程与机制诊断，不代表真实历史验证结果，不可直接用于应急决策。"
    subject = "深圳市重点城区与产业功能区（Shenzhen Metropolitan Area）" if city_name == "Shenzhen" else "北京市 16 个行政区（正式区边界面积权重映射）"
    spatial_note = (
        "各区域由于地形高程、沿海距离、路网连通冗余、功能混合度及通勤节律的异质性，表现出空间分异："
        if city_name == "Shenzhen"
        else "排名依据真实移动性、OD、WorldPop、OSM 与合成情景；OSM 覆盖限制在来源声明中列示："
    )
    content = f"""# {city_name}城市系统韧性情景推演报告
{warning_banner}> [!NOTE]
> **研究原型与数据来源声明**: {source_note}

**分析对象**: {subject}
**扰动情景**: {hazard_desc}（{scenario_desc}）
**预测范式**: 基于 ReAct 多视角领域智能体与证据综合闭环系统

---

## 一、 宏观中断与恢复时序核心指标
- **最大活动损失 (Maximum Activity Loss)**: {indicators['Maximum Activity Loss']}
- **累积活动受损总量 (Cumulative Activity Loss)**: {indicators['Cumulative Activity Loss']}
- **预计恢复时长 (Recovery Time)**: {indicators['Recovery Time']}
- **损失峰值时刻 (Peak Loss Hour)**: {indicators['Peak Loss Hour']}
- **指标来源 (Summary Metric Source)**: {getattr(getattr(pred, 'provenance', None), 'summary_metric_source', 'monte_carlo_physics')}
- **曲线来源 (Curve Source)**: {getattr(getattr(pred, 'provenance', None), 'curve_source', 'monte_carlo_physics')}
- **时序曲线指标来源 (Curve Metric Source)**: {getattr(getattr(pred, 'provenance', None), 'curve_metric_source', 'monte_carlo_physics')}
- **模型状态 (Model Status)**: {getattr(getattr(pred, 'provenance', None), 'model_status', 'untrained_fallback')}
- **模型训练标签来源 (Training Label Source)**: {getattr(getattr(pred, 'provenance', None), 'training_label_source', 'none')}
- **工程测试标记 (Engineering Only)**: {getattr(getattr(pred, 'provenance', None), 'engineering_only', True)}
- **训练事件集合 (Training Event IDs)**: {", ".join(getattr(getattr(pred, 'provenance', None), 'training_event_ids', [])) or 'None'}
- **汇总指标区间来源 (Summary Interval Source)**: {getattr(getattr(pred, 'provenance', None), 'summary_interval_source', 'monte_carlo_quantile')}
- **逐小时曲线区间来源 (Curve Interval Source)**: {getattr(getattr(pred, 'provenance', None), 'curve_interval_source', 'monte_carlo_quantile')}

## 二、 空间脆弱性格局与应急优先干预排名 (Top Priorities)
{spatial_note}

| 优先级 (Rank) | 区域代码 | 区域名称 | 脆弱性指数 (0-1) | 综合韧性指数 (0-1) | 主要脆弱性主导诱因 |
|:---:|:---|:---|:---:|:---:|:---|
"""
    for z in outlook.zone_rankings:
        content += f"| {z.vulnerability_rank} | {z.zone_id} | {z.zone_name} | {z.vulnerability_score:.3f} | {z.composite_resilience_index:.3f} | {z.primary_vulnerability_driver} |\n"

    # Dynamic Top vulnerable zone recommendations
    recommendations_md = ""
    for rank, z in enumerate(outlook.zone_rankings[:4], 1):
        rec_text = (zone_recommendations or {}).get(
            z.zone_id,
            f"该区域脆弱性得分为 {z.vulnerability_score:.3f}，主要受{z.primary_vulnerability_driver}驱动。建议针对该主导诱因前置部署应急监测与工程防御措施。",
        )
        recommendations_md += f"{rank}. **{z.zone_name} ({z.zone_id} - Rank #{z.vulnerability_rank})**:\n   - {rec_text}\n"

    content += f"""
### 重点脆弱区域研判与处置策略：
{recommendations_md}
## 三、 内部模拟一致性基线对比 (Internal Synthetic Benchmarks)
> **方法说明**: 本节“参考值”由启发式模拟器生成，其损失/恢复函数形式（`hazard × (1.10 − R)`、`0.08 + 0.14 × R`）与本框架预测模型相同，因此本框架在此对比中占优是构造使然（循环论证），不能作为方法有效性或预测精度的证据。

| 模型算法 | RMSE (均方根误差) | MAE (绝对误差) | MAPE (%) | R² 决定系数 |
|:---|:---:|:---:|:---:|:---:|
"""
    for b in val.baseline_comparisons:
        content += f"| {b.model_name} | {b.rmse:.4f} | {b.mae:.4f} | {b.mape:.2f}% | {b.r2_score:.4f} |\n"

    # Calculate dynamic baseline conclusion
    proposed_b = next((b for b in val.baseline_comparisons if "Proposed" in b.model_name), None)
    other_baselines = [b for b in val.baseline_comparisons if "Proposed" not in b.model_name]
    if proposed_b and other_baselines:
        strictly_all_better = all(
            proposed_b.rmse < b.rmse
            and proposed_b.mae < b.mae
            and proposed_b.mape < b.mape
            and proposed_b.r2_score > b.r2_score
            for b in other_baselines
        )
        if strictly_all_better:
            baseline_conclusion = "> **内部诊断**: 在当前合成模拟器及其生成标签上，本框架各指标优于所列基线；该结果仅反映内部一致性，不构成真实历史精度或泛化优势证据。"
        else:
            better_baselines = [
                b.model_name
                for b in other_baselines
                if b.rmse < proposed_b.rmse or b.mae < proposed_b.mae or b.mape < proposed_b.mape or b.r2_score > proposed_b.r2_score
            ]
            better_str = "、".join(set(better_baselines)) if better_baselines else "部分对比基线"
            baseline_conclusion = f"> **内部诊断**: 当前合成情景中，本框架与部分基线 ({better_str}) 各有优劣；不能据此推断真实场景性能。"
    else:
        baseline_conclusion = "> **内部诊断**: 已完成当前合成情景的基线对比，尚不构成外部实证。"

    content += f"""
{baseline_conclusion}

## 四、 智能体视角消融实验 (Agent Ablations)
> **方法说明**: 消融误差同样相对于上述合成参考值计算，反映的是各权重对模拟器输出的敏感性，而非真实场景中的视角贡献。

| 消融视角配置 | RMSE | MAE | 精度变化 Δ RMSE (%) | 视角物理机制价值 |
|:---|:---:|:---:|:---:|:---|
"""
    for name, m in val.ablation_results.items():
        delta = m.get("delta_rmse_pct", 0.0)
        if "Full Framework" in name:
            note = "完整框架基准（未消融）"
        elif abs(delta) < 1e-9:
            note = "无显著变化（ΔRMSE ≈ 0）"
        elif delta > 0:
            note = f"移除后内部误差上升 (ΔRMSE +{delta:.2f}%)，在当前合成情景中呈正向关联"
        else:
            note = f"移除后误差反而降低 (ΔRMSE {delta:.2f}%)，在当前合成情景中可能存在冗余或干扰"
        content += f"| {name} | {m['rmse']:.4f} | {m['mae']:.4f} | {delta:+.2f}% | {note} |\n"

    # Calibration dynamic assessment
    picp_pct = val.calibration.picp_95 * 100
    picp_val = val.calibration.picp_95
    if picp_val < 0.93:
        picp_assessment = f"内部覆盖率不足（实际 {picp_pct:.1f}%，低于标称 95.0%）"
    elif picp_val > 0.97:
        picp_assessment = f"内部覆盖率偏高（超出标称值 {(picp_val - 0.95) * 100:.1f} 个百分点）"
    else:
        picp_assessment = f"内部覆盖率接近标称 95.0%（偏差 {abs(picp_val - 0.95) * 100:.1f} 个百分点）"
    calib_summary_text = "该覆盖率仅针对内部模拟器生成标签，不能证明真实灾害区间校准质量；真实校准仍需独立事件数据。"

    content += f"""
## 五、 不确定性校准 (Uncertainty Calibration)
- **95% 预测区间实际覆盖率 (PICP)**: {picp_pct:.1f}% ({picp_assessment})
- **平均区间宽度 (MPIW)**: {val.calibration.mpiw:.4f}
- **Winkler 评分**: {val.calibration.interval_score:.4f}
- **期望校准误差 (ECE)**: {val.calibration.ece:.4f}

{calib_summary_text}
"""
    path.write_text(content, encoding="utf-8")
