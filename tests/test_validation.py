"""Unit tests for validation, baselines, ablations, and calibration."""

from urban_resilience.data.spatial_loader import UrbanSpatialDataLoader
from urban_resilience.data.mobility_loader import MobilityNetworkLoader
from urban_resilience.data.event_intelligence import EventIntelligenceAgent
from urban_resilience.agents.temporal_redundancy import TemporalRedundancyAgent
from urban_resilience.agents.intraday_flexibility import IntradayFlexibilityAgent
from urban_resilience.agents.predictability import PredictabilityAgent
from urban_resilience.agents.spatial_redundancy import SpatialRedundancyAgent
from urban_resilience.agents.functional_mix import FunctionalMixAgent
from urban_resilience.agents.resilience_synthesis import ResilienceSynthesisAgent
from urban_resilience.validation.evaluator import HistoricalEventEvaluator, SimulatorConsistencyEvaluator
from urban_resilience.validation.baselines import BaselineBenchmarkRunner
from urban_resilience.validation.ablation import AgentAblationStudy
from urban_resilience.validation.calibration import UncertaintyCalibrator
from urban_resilience.types import HazardType


def test_validation_and_benchmarks():
    spatial_loader = UrbanSpatialDataLoader(city_name="Shenzhen")
    context = spatial_loader.load_context()
    mobility_loader = MobilityNetworkLoader(context, random_seed=42)
    mob_net = mobility_loader.generate_mobility_dataset(total_hours=48)

    event_agent = EventIntelligenceAgent(context)
    event_ctx = event_agent.create_event_context(
        hazard_type=HazardType.RAIN_STORM,
        event_start_hour=12,
        duration_hours=12,
        peak_intensity=0.80,
        total_simulation_hours=48,
    )

    agents_pool = {
        "temporal": TemporalRedundancyAgent(context, mob_net),
        "flexibility": IntradayFlexibilityAgent(context, mob_net),
        "predictability": PredictabilityAgent(context, mob_net),
        "spatial": SpatialRedundancyAgent(context, mob_net),
        "functional": FunctionalMixAgent(context, mob_net),
    }
    evidences = {k: agent.analyze() for k, agent in agents_pool.items()}

    synthesis_agent = ResilienceSynthesisAgent(context, mob_net)
    prediction, _, _ = synthesis_agent.synthesize(evidences, event_ctx)

    evaluator = SimulatorConsistencyEvaluator(context, mob_net)
    ground_truth = evaluator.generate_reference_outcomes(event_ctx, total_hours=48)

    # 1. Evaluate metrics
    eval_m = evaluator.evaluate_predictions(prediction.predicted_activity, ground_truth, evaluation_window_start=12)
    assert "rmse" in eval_m
    assert "mae" in eval_m
    assert eval_m["rmse"] >= 0.0

    # 2. Benchmark baselines
    benchmarks = BaselineBenchmarkRunner(context, mob_net).run_all_baselines(
        event_ctx, ground_truth, prediction.predicted_activity, eval_start_hour=12
    )
    assert len(benchmarks) == 4
    names = [b.model_name for b in benchmarks]
    assert names[0] == "Seasonal Naive (24h)"
    assert any(name.startswith("Seasonal Naive (") and name != names[0] for name in names)
    assert "Pre-event Ridge AR(1,24)" in names and "Proposed Multi-Agent Framework" in names
    # No superiority assertion: the reference is synthetic and shares the model's functional form.
    assert all(b.rmse == b.rmse and b.rmse >= 0 for b in benchmarks)

    # 3. Ablation Study
    ablation_study = AgentAblationStudy(context, mob_net)
    ablations = ablation_study.run_ablation_experiments(evidences, event_ctx, ground_truth, eval_start_hour=12)
    assert "Full Framework" in ablations
    assert "w/o Spatial Redundancy" in ablations
    assert len(ablations) == 6

    # 4. Calibration
    calib = UncertaintyCalibrator.evaluate_calibration(prediction, ground_truth, eval_start_hour=12)
    assert 0.0 <= calib.picp_95 <= 1.0
    assert calib.mpiw > 0.0
    assert calib.interval_score > 0.0


def test_simulator_consistency_naming_is_explicit():
    from urban_resilience.types import ValidationResult

    assert HistoricalEventEvaluator is SimulatorConsistencyEvaluator
    assert SimulatorConsistencyEvaluator.is_empirical is False
    assert SimulatorConsistencyEvaluator.validation_kind == "internal_simulator_consistency"
    fields = ValidationResult.__dataclass_fields__
    assert fields["is_empirical"].default is False
    assert fields["validation_kind"].default == "internal_simulator_consistency"


def test_proportional_ablation_weights_keep_ratios():
    import pytest

    from urban_resilience.config import AgentWeightConfig
    from urban_resilience.validation.ablation import proportional_ablation_weights

    base = AgentWeightConfig().as_dict()
    ablated = proportional_ablation_weights(base, "spatial_redundancy")
    assert ablated["spatial_redundancy"] == 0.0
    assert sum(ablated.values()) == pytest.approx(1.0)
    assert ablated["temporal_redundancy"] / ablated["predictability"] == pytest.approx(
        base["temporal_redundancy"] / base["predictability"]
    )
    AgentWeightConfig(**ablated)  # passes the sum-to-one validator


def test_reference_baselines_use_only_pre_event_history():
    import numpy as np

    from urban_resilience.validation.baselines import forecast_reference_baselines

    hours = 24 * 9
    history = 1.0 + 0.5 * np.sin(np.arange(hours) * 2 * np.pi / 24)
    poisoned = history.copy()
    poisoned[200:] = 99.0  # post-event values must never be read
    clean = forecast_reference_baselines(history, 200, hours, history)
    leaked = forecast_reference_baselines(poisoned, 200, hours, poisoned)
    for name in clean.named():
        assert np.allclose(clean.named()[name], leaked.named()[name])
    assert clean.long_cycle_hours == 168


def test_sensitivity_analysis_covers_parameters_and_weights():
    from urban_resilience.config import AgentWeightConfig, SimulationConfig, SynthesisParameters
    from urban_resilience.data.event_intelligence import EventIntelligenceAgent
    from urban_resilience.data.spatial_loader import UrbanSpatialDataLoader
    from urban_resilience.orchestration import SupervisorAgent
    from urban_resilience.types import HazardType
    from urban_resilience.validation.sensitivity import run_sensitivity_analysis, summarize_sensitivity

    context = UrbanSpatialDataLoader(city_name="Shenzhen").load_context()
    cfg = SimulationConfig(total_hours=48, event_start_hour=12, event_duration_hours=12, monte_carlo_samples=8)
    mob = MobilityNetworkLoader(context, random_seed=42).generate_mobility_dataset(total_hours=48)
    evidences = SupervisorAgent(urban_context=context, mobility_network=mob).execute_domain_analysis()
    event = EventIntelligenceAgent(context).create_event_context(
        hazard_type=HazardType.RAIN_STORM, event_start_hour=12, duration_hours=12, total_simulation_hours=48
    )
    table = run_sensitivity_analysis(context, mob, evidences, event, sim_config=cfg, steps=(-0.2, 0.2))
    expected = len(SynthesisParameters.model_fields) * 2 + len(AgentWeightConfig().as_dict()) * 2
    assert len(table) == expected
    assert table["ranking_spearman_vs_base"].between(-1, 1).all()
    summary = summarize_sensitivity(table)
    assert set(summary["group"]) == {"synthesis_parameter", "agent_weight"}
