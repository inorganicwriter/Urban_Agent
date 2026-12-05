"""Tests for official Beijing ex-ante warning metadata."""

import pandas as pd

from urban_resilience.data.beijing_warning_event_builder import WARNINGS
from urban_resilience.data.external_loader import ExternalEventMeta


def test_official_warnings_are_strictly_ex_ante():
    for warning in WARNINGS:
        start = pd.Timestamp(warning["start_time"])
        forecast = pd.Timestamp(warning["forecast_available_time"])
        assert forecast <= start - pd.Timedelta(hours=20)
        meta = ExternalEventMeta(
            event_id=warning["event_id"],
            city_name="Beijing",
            hazard_type="extreme_heat",
            start_time=start.to_pydatetime(),
            end_time=(start + pd.Timedelta(hours=6)).to_pydatetime(),
            forecast_available_time=forecast.to_pydatetime(),
            lead_time_hours=20,
            duration_hours=6,
            total_hours=120,
            event_start_hour=48,
            peak_intensity=0.925,
            hazard_forecast_source=warning["source_name"],
            hazard_forecast_available_time=forecast.to_pydatetime(),
            role="test",
            data_kind="observed",
            provenance_status="verified",
            input_mode="ex_ante_forecast",
        )
        assert meta.input_mode == "ex_ante_forecast"
        assert meta.hazard_distribution is None
        assert meta.provenance_status == "verified"
