"""Historical numerical forecast downloads for Beijing event packages."""

from __future__ import annotations

import hashlib
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, Tuple

import pandas as pd

from prepare_beijing_data import coordinates, read_json
from urban_resilience.config import ProjectPaths
from urban_resilience.data.beijing_context_builder import ADC_TO_ZONE

RAW = ProjectPaths.DATA_DIR / "beijing_sources" / "raw"
BASE_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"
DOCUMENTATION_URL = "https://open-meteo.com/en/docs/historical-forecast-api"


def file_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_cma_grapes_event_forecast(candidate: Dict[str, Any], event_dir: Path) -> Tuple[Path, Dict[str, str]]:
    features = read_json(RAW / "beijing_districts_datav.geojson")["features"]
    raw_checksums: Dict[str, str] = {}
    rows = []
    for feature in features:
        adcode = feature["properties"]["adcode"]
        points = list(coordinates(feature["geometry"]))
        longitude = sum(point[0] for point in points) / len(points)
        latitude = sum(point[1] for point in points) / len(points)
        target = RAW / f"forecast_cma_grapes_{candidate['event_id']}_{adcode}.json"
        if not target.exists():
            params = urllib.parse.urlencode({
                "latitude": f"{latitude:.6f}",
                "longitude": f"{longitude:.6f}",
                "start_date": candidate["date"],
                "end_date": candidate["date"],
                "hourly": "temperature_2m,precipitation,rain,wind_speed_10m",
                "timezone": "Asia/Shanghai",
                "models": "cma_grapes_global",
            })
            request = urllib.request.Request(
                f"{BASE_URL}?{params}",
                headers={"User-Agent": "UrbanResilienceResearch/1.0"},
            )
            for attempt in range(3):
                try:
                    with urllib.request.urlopen(request, timeout=120) as response:
                        target.write_bytes(response.read())
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(5 * (attempt + 1))
        raw_checksums[target.name] = file_sha256(target)
        payload = read_json(target)
        hourly = payload["hourly"]
        for index, timestamp in enumerate(hourly["time"]):
            rows.append({
                "timestamp": pd.Timestamp(timestamp).tz_localize("Asia/Shanghai").isoformat(),
                "zone_id": ADC_TO_ZONE[adcode],
                "model": "cma_grapes_global",
                "temperature_2m": hourly["temperature_2m"][index],
                "precipitation": hourly["precipitation"][index],
                "rain": hourly["rain"][index],
                "wind_speed_10m": hourly["wind_speed_10m"][index],
            })
    output = event_dir / "model_forecast_weather.csv"
    pd.DataFrame(rows).to_csv(output, index=False)
    return output, raw_checksums
