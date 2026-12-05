"""Tests for historical numerical forecast event integration."""

import json
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import pandas as pd

from urban_resilience.data import model_forecast


def test_cma_grapes_download_and_event_csv(tmp_path: Path, monkeypatch):
    monkeypatch.setattr(model_forecast, "RAW", tmp_path)
    (tmp_path / "beijing_districts_datav.geojson").write_text(
        json.dumps(
            {
                "features": [
                    {
                        "properties": {"adcode": 110101},
                        "geometry": {
                            "coordinates": [[[116.3, 39.8], [116.5, 39.8], [116.5, 40.0], [116.3, 40.0], [116.3, 39.8]]]
                        },
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    captured = {}

    class FakeResponse:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return json.dumps(
                {
                    "hourly": {
                        "time": ["2024-05-19T00:00"],
                        "temperature_2m": [20.0],
                        "precipitation": [1.1],
                        "rain": [1.1],
                        "wind_speed_10m": [3.0],
                    }
                }
            ).encode()

    def fake_urlopen(request, timeout):
        captured.update(parse_qs(urlparse(request.full_url).query))
        return FakeResponse()

    monkeypatch.setattr("urban_resilience.data.model_forecast.urllib.request.urlopen", fake_urlopen)
    output, checksums = model_forecast.build_cma_grapes_event_forecast(
        {"event_id": "BJ_TEST", "date": "2024-05-19"}, tmp_path
    )

    assert captured["models"] == ["cma_grapes_global"]
    frame = pd.read_csv(output)
    assert frame.loc[0, "zone_id"] == "BJ_DONGCHENG"
    assert frame.loc[0, "precipitation"] == 1.1
    assert len(checksums) == 1
    assert output.name == "model_forecast_weather.csv"
