"""Tests for split-conformal interval calibration."""

import numpy as np

from urban_resilience.validation.conformal import (
    absolute_residual_quantile,
    interval_coverage,
    symmetric_conformal_interval,
)


def test_conformal_calibration_is_applied_to_independent_hours():
    observed = np.array([0.0, 0.0, 1.0, 4.0, 8.0, 10.0])
    predicted = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    radius = absolute_residual_quantile(observed, predicted, eval_start_hour=2, confidence=0.75)
    assert radius == 10.0

    lower, upper = symmetric_conformal_interval(predicted, radius)
    coverage, width = interval_coverage(observed, lower, upper, eval_start_hour=4)
    assert coverage == 1.0
    assert width == 10.0
    assert lower[0] == 0.0
