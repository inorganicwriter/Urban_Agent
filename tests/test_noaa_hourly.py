"""Tests for NOAA station normalization without network access."""

import numpy as np
import pandas as pd

from urban_resilience.data.noaa_hourly import normalize_noaa_dataframe


def test_noaa_report_priority_aggregation_and_missing_precipitation():
    frame = pd.DataFrame(
        [
            {
                "STATION": 54511099999,
                "DATE": "2024-01-01T00:00:00",
                "REPORT_TYPE": "FM-15",
                "TMP": "+0100,1",
                "WND": "060,1,N,0010,1",
                "AA1": "01,9999,9,9",
                "NAME": "AIRPORT",
                "LATITUDE": 40.0,
                "LONGITUDE": 116.0,
                "ELEVATION": 35.0,
            },
            {
                "STATION": 54511099999,
                "DATE": "2024-01-01T00:00:00",
                "REPORT_TYPE": "FM-12",
                "TMP": "+0120,1",
                "WND": "060,1,N,0010,1",
                "AA1": "01,0010,5,1",
                "NAME": "AIRPORT",
                "LATITUDE": 40.0,
                "LONGITUDE": 116.0,
                "ELEVATION": 35.0,
            },
            {
                "STATION": 54511099999,
                "DATE": "2024-01-01T00:30:00",
                "REPORT_TYPE": "FM-15",
                "TMP": "+0140,1",
                "WND": "060,1,N,0010,1",
                "AA1": "01,9999,9,9",
                "NAME": "AIRPORT",
                "LATITUDE": 40.0,
                "LONGITUDE": 116.0,
                "ELEVATION": 35.0,
            },
            {
                "STATION": 54511099999,
                "DATE": "2024-01-01T01:00:00",
                "REPORT_TYPE": "FM-15",
                "TMP": "+9999,9",
                "WND": "999,9,N,9999,9",
                "AA1": "01,9999,9,9",
                "NAME": "AIRPORT",
                "LATITUDE": 40.0,
                "LONGITUDE": 116.0,
                "ELEVATION": 35.0,
            },
        ]
    )

    hourly = normalize_noaa_dataframe(frame)

    assert len(hourly) == 2
    assert hourly.iloc[0].temperature_2m == 13.0
    assert hourly.iloc[0].precipitation == 1.0
    assert hourly.iloc[0].wind_speed_10m == 1.0
    assert hourly.iloc[0].source_report_type == "FM-12+FM-15"
    assert hourly.iloc[0].timestamp == "2024-01-01T08:00:00+08:00"
    assert np.isnan(hourly.iloc[1].temperature_2m)
    assert np.isnan(hourly.iloc[1].precipitation)
    assert np.isnan(hourly.iloc[1].wind_speed_10m)
