"""City registry separating the Beijing research pipeline from Shenzhen test fixtures."""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from urban_resilience.config import SimulationConfig
from urban_resilience.types import MobilityNetwork, UrbanContext

DEFAULT_CITY = "Beijing"
_CITY_ALIASES = {
    "beijing": "Beijing",
    "北京": "Beijing",
    "shenzhen": "Shenzhen",
    "shenzhen metropolitan area": "Shenzhen",
    "深圳": "Shenzhen",
}


def canonical_city_name(city_name: str) -> str:
    canonical = _CITY_ALIASES.get(city_name.strip().lower())
    if canonical is None:
        raise ValueError(f"Unsupported city '{city_name}'. Supported cities: Beijing, Shenzhen.")
    return canonical


def supported_cities() -> Tuple[str, ...]:
    return "Beijing", "Shenzhen"


def load_city_context(city_name: str, event_id: Optional[str] = None) -> UrbanContext:
    canonical = canonical_city_name(city_name)
    if canonical == "Beijing":
        if event_id:
            from urban_resilience.data.beijing_historical_context import load_historical_context

            return load_historical_context(event_id)
        from urban_resilience.data.beijing_loader import BeijingSpatialDataLoader

        return BeijingSpatialDataLoader().load_context()
    from urban_resilience.data.spatial_loader import UrbanSpatialDataLoader

    return UrbanSpatialDataLoader(city_name=canonical).load_context()


def build_city_mobility_networks(
    urban_context: UrbanContext,
    sim_config: SimulationConfig,
) -> Tuple[MobilityNetwork, MobilityNetwork]:
    if urban_context.city_name == "Beijing":
        from urban_resilience.data.beijing_loader import BeijingMobilityLoader

        return BeijingMobilityLoader(urban_context).build_networks(sim_config)

    from urban_resilience.data.mobility_loader import MobilityNetworkLoader

    loader = MobilityNetworkLoader(urban_context, random_seed=sim_config.random_seed)
    network = loader.generate_mobility_dataset(
        total_hours=sim_config.total_hours,
        start_hour_of_day=sim_config.start_hour_of_day,
        start_day_of_week=sim_config.start_day_of_week,
        start_datetime=sim_config.start_datetime,
    )
    return network, network


def beijing_default_settings() -> Dict[str, Any]:
    from urban_resilience.data.beijing_loader import BeijingSpatialDataLoader

    registry = BeijingSpatialDataLoader().load_registry()
    return dict(registry["analysis_window"])
