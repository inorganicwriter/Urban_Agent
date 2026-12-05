"""Baseline forecasts shared by the internal consistency check and external hindcast validation.

All baselines use only pre-event history: 24h seasonal naive, 168h seasonal naive (24h when less than a week of
history exists) and a Ridge AR(1,24) fitted on pre-event hours. The former fixed 0.85 attenuation "AR" and a
Ridge regression fitted to the hazard input (not to any outcome) were removed; they were strawmen.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

from urban_resilience.config import compute_baseline_mean
from urban_resilience.types import BaselineComparison, EventContext, MobilityNetwork, UrbanContext

logger = logging.getLogger(__name__)

PROPOSED_MODEL_NAME = "Proposed Multi-Agent Framework"


@dataclass
class ReferenceForecasts:
    seasonal_24: np.ndarray
    seasonal_long: np.ndarray
    ridge_ar: np.ndarray
    long_cycle_hours: int

    def named(self) -> Dict[str, np.ndarray]:
        long_name = (
            "Seasonal Naive (168h)" if self.long_cycle_hours == 168 else "Seasonal Naive (24h; 168h unavailable)"
        )
        return {
            "Seasonal Naive (24h)": self.seasonal_24,
            long_name: self.seasonal_long,
            "Pre-event Ridge AR(1,24)": self.ridge_ar,
        }


def forecast_reference_baselines(
    history: np.ndarray, start: int, total_h: int, fallback: np.ndarray
) -> ReferenceForecasts:
    """Builds pre-event-only baseline forecasts over ``[0, total_h)``.

    ``history[:start]`` is the observed pre-event series; values from ``start`` on are never read.
    ``fallback`` supplies hours before the first 24h cycle exists.
    """
    seasonal_24 = np.zeros(total_h)
    seasonal_24[:start] = history[:start]
    for hour in range(start, total_h):
        seasonal_24[hour] = seasonal_24[hour - 24] if hour >= 24 else fallback[hour]

    long_cycle = 168 if start >= 168 else 24
    seasonal_long = seasonal_24.copy()
    for hour in range(start, total_h):
        seasonal_long[hour] = seasonal_long[hour - long_cycle]

    ridge_ar = seasonal_24.copy()
    train_x = [[history[hour - 1], history[hour - 24]] for hour in range(24, start)]
    train_y = [history[hour] for hour in range(24, start)]
    model = Ridge(alpha=1.0).fit(np.asarray(train_x), np.asarray(train_y)) if len(train_y) >= 8 else None
    for hour in range(start, total_h):
        if model is None:
            ridge_ar[hour] = ridge_ar[hour - 24]
        else:
            ridge_ar[hour] = max(0.0, float(model.predict([[ridge_ar[hour - 1], ridge_ar[hour - 24]]])[0]))
    return ReferenceForecasts(seasonal_24, seasonal_long, ridge_ar, long_cycle)


def score_forecast(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> BaselineComparison:
    return BaselineComparison(
        model_name=name,
        rmse=float(np.sqrt(mean_squared_error(y_true, y_pred))),
        mae=float(mean_absolute_error(y_true, y_pred)),
        mape=float(np.mean(np.abs((y_true - y_pred) / np.maximum(y_true, 1e-9)))) * 100.0,
        r2_score=float(r2_score(y_true, y_pred)),
    )


class BaselineBenchmarkRunner:
    """Scores the shared pre-event baselines and the multi-agent forecast against a reference series."""

    def __init__(self, urban_context: UrbanContext, mobility_network: MobilityNetwork, lead_time_hours: int = 12):
        self.urban_context = urban_context
        self.mobility_network = mobility_network
        self.lead_time_hours = lead_time_hours

    def run_all_baselines(
        self,
        event_context: EventContext,
        ground_truth: np.ndarray,
        multi_agent_pred: np.ndarray,
        eval_start_hour: int = 24,
    ) -> List[BaselineComparison]:
        if eval_start_hour >= len(ground_truth):
            raise ValueError(f"eval_start_hour ({eval_start_hour}) must be < len(ground_truth) ({len(ground_truth)})")
        total_h = len(ground_truth)
        raw = self.mobility_network.hourly_time_series.sum(axis=1).values[:total_h]
        b_mean = compute_baseline_mean(
            raw, event_start_hour=event_context.event_start_hour, lead_time_hours=self.lead_time_hours
        )
        baseline_norm = raw / b_mean
        start = event_context.event_start_hour
        forecasts = forecast_reference_baselines(baseline_norm, start, total_h, baseline_norm)

        y_true = ground_truth[eval_start_hour:]
        results = [score_forecast(name, y_true, pred[eval_start_hour:]) for name, pred in forecasts.named().items()]
        results.append(score_forecast(PROPOSED_MODEL_NAME, y_true, multi_agent_pred[:total_h][eval_start_hour:]))
        return results
