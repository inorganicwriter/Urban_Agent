"""Builds hourly Beijing Capital Airport observations from NOAA ISD source records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths

RAW = ProjectPaths.DATA_DIR / "beijing_sources" / "raw" / "noaa"
PROCESSED = ProjectPaths.DATA_DIR / "beijing_sources" / "processed"
SOURCE = RAW / "54511099999_2024.csv"
OUTPUT = PROCESSED / "noaa_54511099999_2024_hourly.csv"
REGISTRY = ProjectPaths.DATA_DIR / "beijing_sources" / "noaa_hourly.json"
REPORT_PRIORITY = {"FM-12": 0, "FM-15": 1, "FM-16": 2}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_temperature(value: Any) -> float:
    try:
        raw, quality = str(value).split(",")[:2]
        if quality == "9" or int(raw) == 9999:
            return np.nan
        return int(raw) / 10.0
    except (ValueError, TypeError):
        return np.nan


def parse_wind(value: Any) -> float:
    try:
        parts = str(value).split(",")
        if parts[4] == "9" or int(parts[3]) == 9999:
            return np.nan
        return int(parts[3]) / 10.0
    except (ValueError, TypeError, IndexError):
        return np.nan


def parse_precipitation(value: Any) -> float:
    try:
        parts = str(value).split(",")
        if parts[2] == "9" or int(parts[1]) == 9999:
            return np.nan
        return int(parts[1]) / 10.0
    except (ValueError, TypeError, IndexError):
        return np.nan


def normalize_noaa_dataframe(frame: pd.DataFrame) -> pd.DataFrame:
    required = {"STATION", "DATE", "REPORT_TYPE", "TMP", "WND", "AA1", "NAME", "LATITUDE", "LONGITUDE", "ELEVATION"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"NOAA source is missing columns: {sorted(missing)}")
    records = frame.copy()
    records["timestamp_utc"] = pd.to_datetime(records["DATE"], utc=True)
    records["temperature_2m"] = records["TMP"].map(parse_temperature)
    records["wind_speed_10m"] = records["WND"].map(parse_wind)
    records["precipitation"] = records["AA1"].map(parse_precipitation)
    records["priority"] = records["REPORT_TYPE"].map(REPORT_PRIORITY).fillna(99)
    records["source_row"] = np.arange(len(records))
    records = records.sort_values(["timestamp_utc", "priority", "source_row"], ascending=[True, True, False])
    records = records.drop_duplicates("timestamp_utc", keep="first")
    records["hour_utc"] = records["timestamp_utc"].dt.floor("h")
    grouped = records.groupby("hour_utc", sort=True)
    hourly = grouped.agg(
        temperature_2m=("temperature_2m", "mean"),
        precipitation=("precipitation", lambda values: values.sum(min_count=1)),
        wind_speed_10m=("wind_speed_10m", "mean"),
        source_report_type=("REPORT_TYPE", lambda values: "+".join(sorted(set(values)))),
        source_row_count=("STATION", "size"),
        station_id=("STATION", "first"),
        station_name=("NAME", "first"),
        latitude=("LATITUDE", "first"),
        longitude=("LONGITUDE", "first"),
        elevation_m=("ELEVATION", "first"),
    ).reset_index()
    hourly["timestamp_utc"] = hourly["hour_utc"].dt.strftime("%Y-%m-%dT%H:%M:%S+00:00")
    hourly["timestamp"] = hourly["hour_utc"].dt.tz_convert("Asia/Shanghai").dt.strftime("%Y-%m-%dT%H:%M:%S+08:00")
    return hourly[[
        "timestamp_utc", "timestamp", "station_id", "station_name", "latitude", "longitude", "elevation_m",
        "temperature_2m", "precipitation", "wind_speed_10m", "source_report_type", "source_row_count", "hour_utc",
    ]]


def build_noaa_hourly() -> Dict[str, Any]:
    if not SOURCE.is_file():
        raise FileNotFoundError(SOURCE)
    PROCESSED.mkdir(parents=True, exist_ok=True)
    source_frame = pd.read_csv(SOURCE, low_memory=False)
    hourly = normalize_noaa_dataframe(source_frame)
    output = hourly.drop(columns=["hour_utc"])
    output.to_csv(OUTPUT, index=False)
    first = source_frame.iloc[0]
    registry = {
        "dataset_id": "NOAA-ISD-54511099999-2024",
        "data_kind": "observed_station_hourly",
        "provenance_status": "unverified",
        "source_name": "NOAA NCEI Integrated Surface Database",
        "source_url": "https://noaa-global-hourly-pds.s3.amazonaws.com/2024/54511099999.csv",
        "license": "NOAA public data",
        "raw_file": str(SOURCE.relative_to(ProjectPaths.ROOT_DIR)),
        "raw_file_sha256": file_sha256(SOURCE),
        "processed_file": str(OUTPUT.relative_to(ProjectPaths.ROOT_DIR)),
        "station": {
            "id": int(first["STATION"]),
            "name": first["NAME"],
            "latitude": float(first["LATITUDE"]),
            "longitude": float(first["LONGITUDE"]),
            "elevation_m": float(first["ELEVATION"]),
        },
        "source_timezone": "UTC",
        "processed_timezone": "Asia/Shanghai",
        "raw_row_count": len(source_frame),
        "hourly_row_count": len(output),
        "expected_hour_count_2024_leap_year": 8784,
        "missing_hour_count": int(8784 - len(output)),
        "temperature_coverage_hours": int(output.temperature_2m.notna().sum()),
        "precipitation_coverage_hours": int(output.precipitation.notna().sum()),
        "wind_coverage_hours": int(output.wind_speed_10m.notna().sum()),
        "start_time_utc": output.timestamp_utc.min(),
        "end_time_utc": output.timestamp_utc.max(),
        "aggregation_method": "Prefer FM-12 then FM-15 then FM-16 per source timestamp; mean temperature/wind per UTC hour; sum AA1 precipitation; missing values remain null, never zero-filled",
        "coverage_role": "single_airport_station_not_16_district_complete",
        "quality_control": "Source report types and null flags retained; no interpolation or post-event forecast substitution",
    }
    REGISTRY.write_text(json.dumps(registry, ensure_ascii=False, indent=2), encoding="utf-8")
    return registry


def load_noaa_hourly(start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
    if not OUTPUT.is_file():
        build_noaa_hourly()
    frame = pd.read_csv(OUTPUT)
    timestamps = pd.to_datetime(frame["timestamp"])
    start = start.tz_convert("Asia/Shanghai") if start.tzinfo else start.tz_localize("Asia/Shanghai")
    end = end.tz_convert("Asia/Shanghai") if end.tzinfo else end.tz_localize("Asia/Shanghai")
    return frame[(timestamps >= start) & (timestamps < end)].copy()


if __name__ == "__main__":
    build_noaa_hourly()
