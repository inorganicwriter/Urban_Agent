"""Split-conformal interval calibration for event-level validation diagnostics."""

from __future__ import annotations

from typing import Tuple

import numpy as np


def absolute_residual_quantile(
    observed: np.ndarray,
    predicted: np.ndarray,
    eval_start_hour: int,
    confidence: float = 0.95,
) -> float:
    observed = np.asarray(observed, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    residuals = np.abs(observed - predicted)[eval_start_hour:]
    residuals = residuals[np.isfinite(residuals)]
    if not residuals.size:
        raise ValueError("No finite residuals available for conformal calibration")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    return float(np.quantile(residuals, confidence, method="higher"))


def symmetric_conformal_interval(predicted: np.ndarray, radius: float) -> Tuple[np.ndarray, np.ndarray]:
    if not np.isfinite(radius) or radius < 0:
        raise ValueError("Conformal radius must be finite and non-negative")
    predicted = np.asarray(predicted, dtype=float)
    return np.maximum(0.0, predicted - radius), predicted + radius


def interval_coverage(
    observed: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    eval_start_hour: int,
) -> Tuple[float, float]:
    observed = np.asarray(observed, dtype=float)[eval_start_hour:]
    lower = np.asarray(lower, dtype=float)[eval_start_hour:]
    upper = np.asarray(upper, dtype=float)[eval_start_hour:]
    covered = (observed >= lower) & (observed <= upper)
    return float(np.mean(covered)), float(np.mean(upper - lower))
