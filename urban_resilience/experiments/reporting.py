"""Markdown rendering for orchestration experiment suites."""

from __future__ import annotations

from typing import Any

import pandas as pd


def render_experiment_markdown(suite: Any) -> str:
    seeds_str = ", ".join(str(seed) for seed in suite.event_seeds)
    lines = ["# Urban Resilience Orchestration - Four-Group Ablation Experiment", ""]
    if suite.synthetic_artifact_warning:
        lines.extend(
            [
                "> [!WARNING]",
                "> **Synthetic Predictor Artifact**: 当前实验使用了 synthetic simulator 标签训练的预测模型，不是真实历史灾害模型。",
                "",
            ]
        )
    observed = suite.mobility_provenance.get("data_kind") == "observed"
    data_note = (
        "Real pre-event mobility is combined with synthetic hazard scenarios and labels for engineering evaluation."
        if observed
        else "All hazard events, mobility networks, and target labels are synthetically generated for workflow verification."
    )
    lines.extend(
        [
            "> [!NOTE]",
            "> **Engineering Smoke Test Status**: `engineering_only = True`. " + data_note,
            "> They do NOT represent empirical historical ground truth.",
            "",
            f"- **Event Seeds**: `[{seeds_str}]`",
            f"- **Single Adaptive Domain**: `{suite.single_adaptive_domain}`",
            f"- **Engineering Only**: `{suite.engineering_only}`",
            "",
            "## 1. Multi-Seed Aggregated Performance (Mean ± Std [95% CI])",
            "",
            "| Group | Orchestration | Status | Coordination | Stop Reason | Max Loss (Mean ± Std [95% CI]) | Recovery Time (Mean ± Std [95% CI]) | Resilience Score | Avg Follow-ups | Avg Tokens | Avg Time (s) | Training Label | Engineering Only |",
            "| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for _, row in suite.summary_df.iterrows():
        loss_mean = row.get("city_max_loss_mean", row.get("city_max_loss", 0.0)) * 100.0
        loss_std = row.get("city_max_loss_std", 0.0) * 100.0
        loss_low = row.get("city_max_loss_ci95_lower", row.get("city_max_loss", 0.0)) * 100.0
        loss_high = row.get("city_max_loss_ci95_upper", row.get("city_max_loss", 0.0)) * 100.0
        rec_mean = row.get("city_recovery_time_hours_mean", row.get("city_recovery_time_hours", 0.0))
        rec_std = row.get("city_recovery_time_hours_std", 0.0)
        rec_low = row.get("city_recovery_time_hours_ci95_lower", rec_mean)
        rec_high = row.get("city_recovery_time_hours_ci95_upper", rec_mean)
        loss = f"{loss_mean:.1f}% ± {loss_std:.1f}% [{loss_low:.1f}%, {loss_high:.1f}%]"
        recovery = f"{rec_mean:.1f}h ± {rec_std:.1f}h [{rec_low:.1f}h, {rec_high:.1f}h]"
        score = row.get("city_resilience_score_mean", row.get("city_resilience_score", 0.5))
        follow_ups = row.get("follow_up_count_mean", row.get("follow_up_count", 0.0))
        tokens = row.get("tokens_used_mean", row.get("tokens_used", 0.0))
        seconds = row.get("execution_time_seconds_mean", row.get("execution_time_seconds", 0.0))
        coordination = str(row.get("coordination_status") or "not_attempted")
        stop = str(row.get("stop_reason") or "none")[:40]
        label = str(row.get("predictor_label_source") or "none")
        engineering = str(row.get("predictor_engineering_only", row.get("engineering_only", True)))
        median = row.get("execution_time_median")
        minimum = row.get("execution_time_min")
        maximum = row.get("execution_time_max")
        if median is not None and minimum is not None and maximum is not None and len(suite.event_seeds) > 1:
            elapsed = f"{median:.2f}s [{minimum:.2f}s, {maximum:.2f}s]"
        else:
            elapsed = f"{seconds:.2f}s"
        lines.append(
            f"| `{row['group']}` | `{row['orchestration_mode']}` | {row['status']} | `{coordination}` | {stop} | "
            f"{loss} | {recovery} | {score:.3f} | {follow_ups:.1f} | {int(tokens)} | {elapsed} | {label} | {engineering} |"
        )

    if suite.results_by_seed:
        lines.extend(
            [
                "",
                "## 2. Paired Seed Comparison (`multi_coordinated` vs Baselines)",
                "",
                "| Seed | Baseline Group | Coordinated Max Loss | Baseline Max Loss | Paired Delta Loss | Coordinated Recovery | Baseline Recovery | Paired Delta Rec (h) | Resilience Score Gain |",
                "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
            ]
        )
        for seed, groups in suite.results_by_seed.items():
            coordinated = groups.get("multi_coordinated")
            if not coordinated:
                continue
            for baseline_group in ("fixed_features", "single_adaptive", "multi_uncoordinated"):
                baseline = groups.get(baseline_group) or (
                    groups.get("single_domain_adaptive") if baseline_group == "single_adaptive" else None
                )
                if not baseline:
                    continue
                delta_loss = (coordinated.city_max_loss - baseline.city_max_loss) * 100.0
                delta_recovery = coordinated.city_recovery_time_hours - baseline.city_recovery_time_hours
                score_gain = coordinated.city_resilience_score - baseline.city_resilience_score
                lines.append(
                    f"| {seed} | `{baseline_group}` | {coordinated.city_max_loss * 100:.1f}% | "
                    f"{baseline.city_max_loss * 100:.1f}% | {delta_loss:+.2f}% | "
                    f"{coordinated.city_recovery_time_hours:.1f}h | {baseline.city_recovery_time_hours:.1f}h | "
                    f"{delta_recovery:+.1f}h | {score_gain:+.4f} |"
                )

    lines.extend(
        [
            "",
            "## 3. Harness Governance & Compliance Audit Metrics",
            "",
            "| Group | Evidence Coverage | Unsupported Claims | Anti-Fab Rejections | Format Recoveries | Tool Success Rate | Follow-up Yield | Conflicts Detected | Conflicts Resolved | Conflict Resolution | Anomalies Detected | Unlocalized Conflicts | Degraded Rate | Degraded Tasks | Failed Tasks | Total Tokens |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )

    def fmt_float(value: Any) -> str:
        return "N/A" if value is None or pd.isna(value) or value == "" else f"{float(value):.2f}"

    def fmt_pct(value: Any) -> str:
        return "N/A" if value is None or pd.isna(value) or value == "" else f"{float(value) * 100:.1f}%"

    for _, row in suite.summary_df.iterrows():
        tokens = int(row.get("tokens_used_mean", row.get("tokens_used", 0.0)))
        lines.append(
            f"| `{row['group']}` | {fmt_float(row.get('evidence_coverage'))} | "
            f"{fmt_float(row.get('unsupported_numeric_claim_rate'))} | "
            f"{int(row.get('anti_fabrication_rejection_count', 0))} | "
            f"{int(row.get('format_recovery_count', 0))} | {fmt_pct(row.get('tool_call_success_rate'))} | "
            f"{fmt_pct(row.get('follow_up_yield'))} | {int(row.get('conflicts_detected', 0))} | "
            f"{int(row.get('conflicts_resolved', 0))} | {fmt_pct(row.get('conflict_resolution_rate'))} | "
            f"{int(row.get('anomalies_detected', 0))} | {int(row.get('unlocalized_conflicts', 0))} | "
            f"{fmt_pct(row.get('degraded_rate'))} | {int(row.get('degraded_count', 0))} | "
            f"{int(row.get('failed_count', 0))} | {tokens} |"
        )

    if suite.raw_df is not None and not suite.raw_df.empty:
        lines.extend(
            [
                "",
                "## 4. Per-Seed Run Breakdown",
                "",
                "| Seed | Group | Run ID | Max Loss (%) | Recovery Time (h) | Resilience Score | Follow-ups | Coordination | Stop Reason | Tokens | Time (s) | Predictor Status | Training Label | Engineering Only | Status |",
                "| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :--- | :--- |",
            ]
        )
        for _, row in suite.raw_df.iterrows():
            coordination = str(row.get("coordination_status") or "not_attempted")
            stop = str(row.get("stop_reason") or "none")[:35]
            label = str(row.get("predictor_label_source") or "none")
            engineering = str(row.get("predictor_engineering_only", row.get("engineering_only", True)))
            lines.append(
                f"| {row['seed']} | `{row['group']}` | `{row['run_id'][:12]}` | {row['city_max_loss'] * 100:.1f}% | "
                f"{row['city_recovery_time_hours']:.1f}h | {row['city_resilience_score']:.3f} | "
                f"{row['follow_up_count']} | `{coordination}` | {stop} | {row['tokens_used']} | "
                f"{row['execution_time_seconds']:.2f}s | {row.get('predictor_status', 'untrained_fallback')} | "
                f"{label} | {engineering} | {row['status']} |"
            )

    lines.extend(
        [
            "",
            "## 5. Operational Disclaimers & Integrity Declarations",
            "- **Single-Domain Reference**: `single_domain_adaptive` evaluates one LLM domain alongside deterministic rules; it is not a monolithic single-agent baseline.",
            "- **Predictor Role**: `engineering_baseline`; empirical accuracy is unverified and not claimed.",
            "- **Data Status**: `engineering_only = True`; "
            + (
                "observed pre-event mobility with synthetic hazard scenarios and labels."
                if observed
                else "all events and labels are synthetic."
            ),
            "- **Empirical Data Status**: `BLOCKED (pending authoritative empirical datasets)`.",
            "",
        ]
    )
    return "\n".join(lines)
