"""Beijing 500m mobility registration, district mapping, and causal data loading."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import h5py
import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths, SimulationConfig
from urban_resilience.types import MobilityNetwork, UrbanContext, UrbanZone


DISTRICTS = [
    ("BJ_DONGCHENG", "Dongcheng", 116.42, 39.93),
    ("BJ_XICHENG", "Xicheng", 116.36, 39.91),
    ("BJ_CHAOYANG", "Chaoyang", 116.48, 39.95),
    ("BJ_FENGTAI", "Fengtai", 116.28, 39.86),
    ("BJ_SHIJINGSHAN", "Shijingshan", 116.22, 39.90),
    ("BJ_HAIDIAN", "Haidian", 116.29, 39.96),
    ("BJ_MENTOUGOU", "Mentougou", 116.09, 39.90),
    ("BJ_FANGSHAN", "Fangshan", 116.14, 39.75),
    ("BJ_TONGZHOU", "Tongzhou", 116.70, 39.90),
    ("BJ_SHUNYI", "Shunyi", 116.65, 40.13),
    ("BJ_CHANGPING", "Changping", 116.23, 40.22),
    ("BJ_DAXING", "Daxing", 116.34, 39.73),
    ("BJ_HUAIROU", "Huairou", 116.63, 40.36),
    ("BJ_PINGGU", "Pinggu", 117.10, 40.14),
    ("BJ_MIYUN", "Miyun", 116.84, 40.38),
    ("BJ_YANQING", "Yanqing", 115.97, 40.47),
]


def _haversine(lon1: float, lat1: float, lon2: np.ndarray, lat2: np.ndarray) -> np.ndarray:
    radius = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat / 2) ** 2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon / 2) ** 2
    return radius * 2 * np.arcsin(np.sqrt(a))


def excluded_interval_overlaps(
    registry: Dict[str, Any], start: pd.Timestamp, end: pd.Timestamp
) -> List[Dict[str, Any]]:
    """Registered low-quality intervals that intersect ``[start, end]`` (inclusive)."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    overlaps = []
    for excluded in registry.get("quality_gate", {}).get("excluded_intervals", []):
        if start <= pd.Timestamp(excluded["end"]) and end >= pd.Timestamp(excluded["start"]):
            overlaps.append(excluded)
    return overlaps


class BeijingSpatialDataLoader:
    """Builds a 16-district context using an explicitly approximate centroid mapping."""

    def __init__(self, registry_path: Optional[Path | str] = None):
        configured = registry_path or os.environ.get("URBAN_BEIJING_REGISTRY")
        self.registry_path = (
            Path(configured)
            if configured
            else ProjectPaths.DATA_DIR / "AI_Resilience" / "beijing_registry.json"
        )
        self.root = self.registry_path.parent

    def load_registry(self) -> Dict[str, Any]:
        with self.registry_path.open("r", encoding="utf-8") as stream:
            return json.load(stream)

    def validate_od_analysis_window(self, start: pd.Timestamp, total_hours: int) -> None:
        registry = self.load_registry()
        registration = registry["files"]["od"]
        coverage_start = pd.Timestamp(registration["start_time"])
        resolution = int(registration.get("time_resolution_minutes", registry.get("time_resolution_minutes", 15)))
        coverage_end = pd.Timestamp(registration["end_time"]) + pd.Timedelta(minutes=resolution)
        timezone = registry["timestamp_timezone"]
        localized = start.tz_convert(timezone) if start.tzinfo is not None else start.tz_localize(timezone)
        end = localized + pd.Timedelta(hours=total_hours)
        if localized < coverage_start or end > coverage_end:
            raise ValueError(
                f"Full analysis window [{localized.isoformat()}, {end.isoformat()}) exceeds registered OD coverage "
                f"[{coverage_start.isoformat()}, {coverage_end.isoformat()}). "
                "It cannot enter core OD mobility validation."
            )

    def load_coordinates(self) -> pd.DataFrame:
        registry = self.load_registry()
        path = self.root / registry["files"]["coordinates"]["path"]
        return pd.read_csv(path, sep="\t")

    def district_indices(self, coordinates: pd.DataFrame) -> np.ndarray:
        longitude = coordinates["longitude"].to_numpy()
        latitude = coordinates["latitude"].to_numpy()
        assignments = np.zeros(len(coordinates), dtype=np.int16)
        for index, (_, _, center_lon, center_lat) in enumerate(DISTRICTS):
            distances = _haversine(center_lon, center_lat, longitude, latitude)
            if index == 0:
                best = distances.copy()
            else:
                update = distances < best
                assignments[update] = index
                best[update] = distances[update]
        return assignments

    def load_context(self) -> UrbanContext:
        context_dir = ProjectPaths.DATA_DIR / "beijing_context"
        if (context_dir / "district_attributes.json").is_file() and (context_dir / "districts.geojson").is_file():
            from urban_resilience.data.beijing_registered_context import load_registered_context

            return load_registered_context(context_dir)

        zone_ids = [district[0] for district in DISTRICTS]
        zones = {}
        unavailable = {
            "population": "unavailable",
            "gdp": "official_district_table_required",
            "functional": "unavailable",
            "drainage": "unavailable",
            "elevation": "unavailable",
            "road_density": "unavailable",
            "transit": "unavailable",
            "hazard_exposure": "unavailable",
        }
        for zone_id, name, longitude, latitude in DISTRICTS:
            zones[zone_id] = UrbanZone(
                zone_id=zone_id,
                name=name,
                latitude=latitude,
                longitude=longitude,
                area_sqkm=0.0,
                population=0.0,
                gdp_per_capita=None,
                is_coastal=False,
                attribute_provenance=dict(unavailable),
            )

        distances = np.zeros((len(DISTRICTS), len(DISTRICTS)))
        for i, (_, _, lon1, lat1) in enumerate(DISTRICTS):
            for j, (_, _, lon2, lat2) in enumerate(DISTRICTS):
                distances[i, j] = _haversine(lon1, lat1, np.array([lon2]), np.array([lat2]))[0]
        distance_df = pd.DataFrame(distances, index=zone_ids, columns=zone_ids)
        adjacency = {
            zone_id: [zone_ids[index] for index in np.argsort(distances[i])[1:4]]
            for i, zone_id in enumerate(zone_ids)
        }
        return UrbanContext(
            city_name="Beijing",
            zones=zones,
            road_adjacency=adjacency,
            transit_lines=[],
            zone_distance_matrix=distance_df,
            provenance={
                "spatial_mapping": "nearest_district_centroid_approximation",
                "road_adjacency": "nearest_neighbor_proxy_not_road_network",
                "static_attributes": "unavailable_not_replaced_with_shenzhen_values",
                "zone_count": len(zones),
            },
        )


class BeijingMobilityLoader:
    """Streams registered HDF5 data and isolates pre-event observations from forecast baselines."""

    def __init__(
        self,
        urban_context: UrbanContext,
        registry_path: Optional[Path | str] = None,
        verify_checksums: bool = True,
    ):
        if urban_context.city_name != "Beijing":
            raise ValueError("BeijingMobilityLoader requires a Beijing UrbanContext.")
        self.urban_context = urban_context
        self.spatial_loader = BeijingSpatialDataLoader(registry_path)
        self.registry = self.spatial_loader.load_registry()
        self.root = self.spatial_loader.root
        self.verify_checksums = verify_checksums
        self.quality_audit: list[Dict[str, Any]] = []
        self.zone_ids = urban_context.zone_ids
        coordinates = self.spatial_loader.load_coordinates()
        self.coordinates = coordinates.set_index("geoid_500", drop=False)
        self.district_by_geoid = dict(zip(coordinates.geoid_500, self.spatial_loader.district_indices(coordinates)))
        self.district_weights: Dict[str, np.ndarray] = {}
        weights_path = ProjectPaths.DATA_DIR / "beijing_context" / "grid_to_district_weights.csv"
        if weights_path.is_file():
            weights = pd.read_csv(weights_path)
            zone_index = {zone_id: index for index, zone_id in enumerate(self.zone_ids)}
            for geoid, group in weights.groupby("source_zone_id"):
                vector = np.zeros(len(self.zone_ids))
                for row in group.itertuples():
                    vector[zone_index[row.model_zone_id]] = row.weight
                self.district_weights[geoid] = vector
        for geoid, district_index in self.district_by_geoid.items():
            if geoid not in self.district_weights:
                self.district_weights[geoid] = np.eye(len(self.zone_ids))[district_index]
        self.spatial_mapping = (
            "district_boundary_area_intersection_with_approximate_500m_squares"
            if weights_path.is_file()
            else self.registry["spatial_mapping"]
        )

    def _verify_file(self, key: str) -> None:
        if not self.verify_checksums:
            return
        registration = self.registry["files"][key]
        path = self.root / registration["path"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(chunk)
        if digest.hexdigest() != registration["sha256"]:
            raise ValueError(f"Checksum mismatch for registered Beijing file: {path}")

    def _validate_window(self, start: pd.Timestamp, hours: int) -> None:
        overlaps = excluded_interval_overlaps(self.registry, start, start + pd.Timedelta(hours=hours))
        if overlaps:
            raise ValueError(f"Selected Beijing window intersects excluded low-quality interval: {overlaps[0]}")

    def _resolution(self, key: str) -> int:
        return int(self.registry["files"][key].get(
            "time_resolution_minutes",
            self.registry.get("time_resolution_minutes", 15),
        ))

    def _slice_start(self, index: np.ndarray, start: pd.Timestamp, hours: int, path: Path, resolution: int) -> int:
        timezone = self.registry["timestamp_timezone"]
        localized = start.tz_convert(timezone) if start.tzinfo is not None else start.tz_localize(timezone)
        target = localized.tz_localize(None).value
        offset = int(np.searchsorted(index, target))
        if offset >= len(index) or index[offset] != target:
            raise ValueError(f"Start timestamp {start} is not present in {path}")
        if 60 % resolution:
            raise ValueError(f"Invalid time resolution {resolution} in {path}")
        count = hours * (60 // resolution)
        if offset + count > len(index):
            raise ValueError(f"Requested {hours} hours exceeds available data in {path}")
        expected = target + np.arange(count, dtype=np.int64) * resolution * 60_000_000_000
        if not np.array_equal(index[offset : offset + count], expected):
            raise ValueError(f"Selected Beijing window contains non-contiguous timestamps in {path}")
        return offset

    def _load_inflow(self, start: pd.Timestamp, hours: int) -> np.ndarray:
        self._verify_file("inflow")
        path = self.root / self.registry["files"]["inflow"]["path"]
        result = np.zeros((hours, len(self.zone_ids)))
        quality_gate = self.registry["quality_gate"]
        minimum_hourly_ratio = float(
            quality_gate.get(
                "minimum_hourly_active_grid_ratio",
                quality_gate.get("minimum_active_grid_ratio", 0.80),
            )
        )
        minimum_timestep_ratio = float(quality_gate.get("minimum_timestep_active_grid_ratio", 0.50))
        steps = 60 // self._resolution("inflow")
        invalid_by_hour = []
        with h5py.File(path, "r") as handle:
            group = self.registry["files"]["inflow"]["hdf_group"]
            index = handle[f"{group}/axis1"][:]
            values = handle[f"{group}/block0_values"]
            offset = self._slice_start(index, start, hours, path, self._resolution("inflow"))
            geoids = [item.decode() for item in handle[f"{group}/axis0"][:]]
            weight_matrix = np.array([self.district_weights[geoid] for geoid in geoids])
            for hour in range(hours):
                chunk = values[offset + hour * steps : offset + (hour + 1) * steps]
                invalid_mask = ~np.isfinite(chunk) | (chunk < 0)
                invalid_by_hour.append(int(invalid_mask.sum()))
                chunk = np.where(invalid_mask, 0.0, chunk)
                active_ratios = (chunk != 0).mean(axis=1)
                hourly_ratio = float(active_ratios.mean())
                if (active_ratios < minimum_timestep_ratio).any() or hourly_ratio < minimum_hourly_ratio:
                    failed = start + pd.Timedelta(hours=hour)
                    raise ValueError(
                        f"Beijing active-grid quality gate failed near {failed}: "
                        f"hourly={hourly_ratio:.4f}, timesteps={active_ratios}"
                    )
                result[hour] = chunk.sum(axis=0) @ weight_matrix
        self.quality_audit.append({
            "source": "inflow",
            "start": start.isoformat(),
            "hours": hours,
            "excluded_invalid_cells_by_hour": invalid_by_hour,
            "excluded_invalid_cell_count": sum(invalid_by_hour),
            "rule": "negative_nonfinite_or_missing_cells_marked_missing_and_excluded_without_imputation",
        })
        return result

    def _load_od(self, start: pd.Timestamp, hours: int) -> Dict[int, pd.DataFrame]:
        self._verify_file("od")
        path = self.root / self.registry["files"]["od"]["path"]
        matrices = {
            hour: np.zeros((len(self.zone_ids), len(self.zone_ids)))
            for hour in range(hours)
        }
        dropped = 0
        invalid_by_hour = []
        steps = 60 // self._resolution("od")
        with h5py.File(path, "r") as handle:
            group = self.registry["files"]["od"]["hdf_group"]
            index = handle[f"{group}/axis1"][:]
            values = handle[f"{group}/block0_values"]
            offset = self._slice_start(index, start, hours, path, self._resolution("od"))
            columns = [item.decode() for item in handle[f"{group}/axis0"][:]]
            pair_indices = []
            origin_weights = []
            destination_weights = []
            for column_index, column in enumerate(columns):
                origin, destination = column.split("|")
                if origin not in self.district_by_geoid or destination not in self.district_by_geoid:
                    dropped += 1
                    continue
                pair_indices.append(column_index)
                origin_weights.append(self.district_weights[origin])
                destination_weights.append(self.district_weights[destination])
            for hour in range(hours):
                chunk = values[offset + hour * steps : offset + (hour + 1) * steps]
                invalid_mask = ~np.isfinite(chunk) | (chunk < 0)
                invalid_by_hour.append(int(invalid_mask.sum()))
                chunk = np.where(invalid_mask, 0.0, chunk)
                flows = chunk.sum(axis=0)[pair_indices]
                matrices[hour] = np.einsum(
                    "n,ni,nj->ij",
                    flows,
                    np.asarray(origin_weights),
                    np.asarray(destination_weights),
                    optimize=True,
                )
        self.quality_audit.append({
            "source": "od",
            "start": start.isoformat(),
            "hours": hours,
            "excluded_invalid_cells_by_hour": invalid_by_hour,
            "excluded_invalid_cell_count": sum(invalid_by_hour),
            "rule": "negative_nonfinite_or_missing_cells_marked_missing_and_excluded_without_imputation",
        })
        if dropped != self.registry["files"]["od"]["pairs_missing_coordinates"]:
            raise ValueError(f"Unexpected missing-coordinate OD pair count: {dropped}")
        return {
            hour: pd.DataFrame(matrix, index=self.zone_ids, columns=self.zone_ids)
            for hour, matrix in matrices.items()
        }

    @staticmethod
    def _profiles(hourly: pd.DataFrame, timestamps: pd.DatetimeIndex) -> Tuple[pd.DataFrame, pd.DataFrame]:
        city = hourly.sum(axis=1).to_numpy()
        frame = pd.DataFrame({"activity": city}, index=timestamps)
        daily = frame.groupby(frame.index.hour).activity.agg(["mean", "median"]).reset_index()
        daily.columns = ["hour", "observed_mean", "observed_median"]
        weekly = frame.groupby(frame.index.dayofweek).activity.mean().reset_index()
        weekly.columns = ["day", "observed_mean"]
        weekly["factor"] = weekly.observed_mean / max(float(weekly.observed_mean.mean()), 1e-9)
        return daily, weekly

    def _network(
        self,
        hourly: pd.DataFrame,
        od: Dict[int, pd.DataFrame],
        timestamps: pd.DatetimeIndex,
        forecast: bool,
    ) -> MobilityNetwork:
        daily, weekly = self._profiles(hourly, timestamps)
        return MobilityNetwork(
            od_matrices=od,
            daily_profiles=daily,
            weekly_profiles=weekly,
            hourly_time_series=hourly,
            time_labels=[timestamp.isoformat() for timestamp in timestamps],
            provenance={
                "dataset_id": self.registry["dataset_id"],
                "data_kind": self.registry["data_kind"],
                "provenance_status": self.registry["provenance_status"],
                "license": self.registry["license"],
                "mobility_source": "observed_pre_event_inflow_and_od",
                "spatial_mapping": self.spatial_mapping,
                "selection_bias": list(self.registry["selection_bias"]),
                "activity_unit": self.registry["activity_unit"],
                "timestamp_timezone": self.registry["timestamp_timezone"],
                "coordinate_reference": self.registry.get("coordinate_reference", "unknown"),
                "quality_exclusions": list(self.quality_audit),
                "baseline_mode": "last_24h_pre_event_cycle" if forecast else "observed_pre_event_only",
                "post_event_observations_used": False,
            },
        )

    def load_observed_window(
        self,
        start: pd.Timestamp,
        total_hours: int,
        require_od: bool = True,
    ) -> Tuple[pd.DataFrame, Dict[int, pd.DataFrame], pd.DatetimeIndex]:
        """Loads an observed evaluation window; never used as model input."""
        if start.tzinfo is None:
            start = start.tz_localize(self.registry["timestamp_timezone"])
        self._validate_window(start, total_hours)
        values = self._load_inflow(start, total_hours)
        od = self._load_od(start, total_hours) if require_od else {}
        timestamps = pd.date_range(start=start, periods=total_hours, freq="h")
        hourly = pd.DataFrame(values, index=np.arange(total_hours), columns=self.zone_ids)
        return hourly, od, timestamps

    def build_networks(self, sim_config: SimulationConfig) -> Tuple[MobilityNetwork, MobilityNetwork]:
        window = self.registry["analysis_window"]
        start = pd.Timestamp(sim_config.start_datetime or window["start_datetime"])
        if start.tzinfo is None:
            start = start.tz_localize(self.registry["timestamp_timezone"])
        pre_hours = sim_config.event_start_hour
        total_hours = sim_config.total_hours
        if pre_hours < 24:
            raise ValueError("Beijing requires at least 24 pre-event hours; 48 or more are recommended.")
        self._validate_window(start, pre_hours)

        hourly_values = self._load_inflow(start, pre_hours)
        od = self._load_od(start, pre_hours)
        timestamps = pd.date_range(start=start, periods=pre_hours, freq="h")
        hourly = pd.DataFrame(hourly_values, index=np.arange(pre_hours), columns=self.zone_ids)
        domain = self._network(hourly, od, timestamps, forecast=False)

        extended_values = np.zeros((total_hours, len(self.zone_ids)))
        extended_od: Dict[int, pd.DataFrame] = {}
        for hour in range(total_hours):
            source = hour if hour < pre_hours else pre_hours - 24 + (hour - pre_hours) % 24
            extended_values[hour] = hourly_values[source]
            extended_od[hour] = od[source].copy()
        extended_timestamps = pd.date_range(start=start, periods=total_hours, freq="h")
        extended = pd.DataFrame(extended_values, index=np.arange(total_hours), columns=self.zone_ids)
        forecast = self._network(extended, extended_od, extended_timestamps, forecast=True)
        return domain, forecast
