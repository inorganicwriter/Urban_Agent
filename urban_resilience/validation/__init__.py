"""Validation, baseline comparisons, agent ablations, and uncertainty calibration."""

from urban_resilience.validation.evaluator import HistoricalEventEvaluator, SimulatorConsistencyEvaluator
from urban_resilience.validation.baselines import BaselineBenchmarkRunner
from urban_resilience.validation.ablation import AgentAblationStudy
from urban_resilience.validation.calibration import UncertaintyCalibrator
from urban_resilience.validation.external_evaluator import (
    ExternalEventEvaluator,
    ExternalValidationReport,
    TemporalMetrics,
    SpatialMetrics,
    UncertaintyMetrics,
)

__all__ = [
    "SimulatorConsistencyEvaluator",
    "HistoricalEventEvaluator",  # deprecated alias
    "BaselineBenchmarkRunner",
    "AgentAblationStudy",
    "UncertaintyCalibrator",
    "ExternalEventEvaluator",
    "ExternalValidationReport",
    "TemporalMetrics",
    "SpatialMetrics",
    "UncertaintyMetrics",
]
