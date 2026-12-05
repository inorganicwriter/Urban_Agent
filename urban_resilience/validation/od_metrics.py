"""Evaluation-only OD disruption and recovery metrics for observed event packages."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd


def _normalized_destination_entropy(flows: np.ndarray) -> float:
    values = np.asarray(flows, dtype=float)
    if values.ndim == 1:
        total = float(values.sum())
        if total <= 0 or len(values) <= 1:
            return 0.0
        probabilities = values / total
        positive = probabilities > 0
        return float(-np.sum(probabilities[positive] * np.log(probabilities[positive])) / np.log(len(values)))
    totals = np.maximum(values.sum(axis=1), 0.0)
    positive = totals > 0
    if not positive.any() or values.shape[1] <= 1:
        return 0.0
    probabilities = values[positive] / totals[positive, None]
    entropies = np.array([-np.sum(row[row > 0] * np.log(row[row > 0])) for row in probabilities])
    return float(np.mean(entropies / np.log(values.shape[1])))


def evaluate_observed_od(
    event_dir: Path,
    meta: Any,
    zone_ids: List[str],
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    path = Path(event_dir) / "od.csv"
    if not path.is_file():
        raise FileNotFoundError(f"Observed OD evaluation requires {path}")
    frame = pd.read_csv(path)
    matrices: Dict[int, np.ndarray] = {}
    for hour, hourly in frame.groupby("hour"):
        matrix = hourly.pivot(
            index="origin_zone_id",
            columns="destination_zone_id",
            values="flow",
        ).reindex(index=zone_ids, columns=zone_ids)
        if matrix.isna().any().any():
            raise ValueError(f"Incomplete observed OD matrix at hour {hour}")
        matrices[int(hour)] = matrix.to_numpy(dtype=float)

    start = int(meta.event_start_hour)
    end = int(meta.total_hours)
    duration = int(meta.duration_hours)
    if start < 24:
        raise ValueError("Observed OD evaluation requires at least 24 pre-event hours.")
    post_hours = list(range(start, end))
    event_hours = list(range(start, min(end, start + duration)))
    recovery_hours = list(range(min(end, start + duration), end))

    def reference_hour(hour: int) -> int:
        return start - 24 + (hour - start) % 24

    records: List[Dict[str, Any]] = []
    for zone_index, zone_id in enumerate(zone_ids):
        actual = {hour: matrices[hour][zone_index, :] for hour in post_hours}
        reference = {hour: matrices[reference_hour(hour)][zone_index, :] for hour in post_hours}
        actual_total = {hour: float(values.sum()) for hour, values in actual.items()}
        reference_total = {hour: float(values.sum()) for hour, values in reference.items()}
        actual_diversity = {hour: _normalized_destination_entropy(values) for hour, values in actual.items()}
        reference_diversity = {hour: _normalized_destination_entropy(values) for hour, values in reference.items()}
        actual_active = {hour: int(np.sum(values > 0)) for hour, values in actual.items()}
        reference_active = {hour: int(np.sum(values > 0)) for hour, values in reference.items()}

        event_ref = sum(reference_total[hour] for hour in event_hours)
        event_actual = sum(actual_total[hour] for hour in event_hours)
        recovery_ref = sum(reference_total[hour] for hour in recovery_hours)
        recovery_actual = sum(actual_total[hour] for hour in recovery_hours)
        all_ref = event_ref + recovery_ref
        all_actual = event_actual + recovery_actual
        peak_change_hour = min(post_hours, key=lambda hour: actual_total[hour] - reference_total[hour])
        last_hours = post_hours[-min(6, len(post_hours)) :]
        last_ref = sum(reference_total[hour] for hour in last_hours)
        last_actual = sum(actual_total[hour] for hour in last_hours)
        records.append(
            {
                "zone_id": zone_id,
                "event_flow_change_ratio": (event_actual - event_ref) / max(event_ref, 1e-9),
                "recovery_flow_ratio": recovery_actual / max(recovery_ref, 1e-9) if recovery_hours else np.nan,
                "post_window_flow_change_ratio": (all_actual - all_ref) / max(all_ref, 1e-9),
                "destination_diversity_change": float(
                    np.mean([actual_diversity[hour] - reference_diversity[hour] for hour in post_hours])
                ),
                "active_destination_change": float(
                    np.mean([actual_active[hour] - reference_active[hour] for hour in post_hours])
                ),
                "last_6h_flow_ratio": last_actual / max(last_ref, 1e-9),
                "largest_flow_decline_ratio": (actual_total[peak_change_hour] - reference_total[peak_change_hour])
                / max(reference_total[peak_change_hour], 1e-9),
                "largest_flow_decline_hour": peak_change_hour,
                "event_reference_flow": event_ref,
                "event_observed_flow": event_actual,
                "recovery_reference_flow": recovery_ref,
                "recovery_observed_flow": recovery_actual,
                "reference_total_flow": all_ref,
                "observed_total_flow": all_actual,
            }
        )
    result = pd.DataFrame(records)
    summary = {
        "zone_count": len(result),
        "evaluation_only": True,
        "reference": "last_24h_pre_event_same_hour_cycle",
        "zero_od_cell_fraction": float((frame["flow"] == 0).mean()),
        "zero_reference_zone_count": int((result["reference_total_flow"] <= 0).sum()),
        "zero_observed_zone_count": int((result["observed_total_flow"] <= 0).sum()),
        "city_event_flow_change_ratio": (
            float(result["event_observed_flow"].sum() - result["event_reference_flow"].sum())
            / max(float(result["event_reference_flow"].sum()), 1e-9)
        ),
        "city_recovery_flow_ratio": (
            float(result["recovery_observed_flow"].sum()) / max(float(result["recovery_reference_flow"].sum()), 1e-9)
        ),
        "median_event_flow_change_ratio": float(result["event_flow_change_ratio"].median()),
        "median_recovery_flow_ratio": float(result["recovery_flow_ratio"].median()),
        "median_destination_diversity_change": float(result["destination_diversity_change"].median()),
        "median_active_destination_change": float(result["active_destination_change"].median()),
        "median_last_6h_flow_ratio": float(result["last_6h_flow_ratio"].median()),
    }
    return summary, result
