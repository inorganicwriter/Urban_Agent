"""Pre-event features: structural leakage guard, coordinate conversion, raster-to-cell assignment."""

import numpy as np
import pandas as pd
import pytest

from urban_resilience.grid.crs import gcj02_to_wgs84, wgs84_to_gcj02
from urban_resilience.grid.features import (
    LeakageError,
    assert_pre_event,
    build_event_features,
    mobility_rhythm_features,
    pre_event_view,
)
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec

TZ = "Asia/Shanghai"


def _cells(n=6):
    return pd.DataFrame(
        {
            "longitude": 116 + 0.006 * np.arange(n),
            "latitude": 40.0,
            "x_km": 0.5 * np.arange(n),
            "y_km": 0.0,
            "col": np.arange(n),
            "row": 0,
        },
        index=pd.Index([f"c{i}" for i in range(n)], name="unit_id"),
    )


def _panel(weeks=10, seed=0):
    ts = pd.date_range("2024-03-04", periods=24 * 7 * weeks, freq="h", tz=TZ)
    rng = np.random.default_rng(seed)
    base = 100 + 80 * np.sin((ts.hour.to_numpy() - 6) / 24 * 2 * np.pi)
    weekend = ts.dayofweek.to_numpy() >= 5
    vals = np.tile(base[:, None], (1, 6)) * np.where(weekend, 0.6, 1.0)[:, None]
    vals *= 1 + 0.05 * rng.standard_normal(vals.shape)
    vals[:, 3] *= 3  # a busier unit
    return GridPanel(ts, vals.astype(np.float32), np.ones(len(ts), bool), _cells())


SPEC = EventSpec("E", pd.Timestamp("2024-04-27 09:00", tz=TZ), pd.Timestamp("2024-04-27 18:00", tz=TZ))


def test_pre_event_view_contains_only_hours_before_cutoff():
    panel = _panel()
    cutoff = SPEC.onset - pd.Timedelta(hours=24)
    view = pre_event_view(panel, cutoff, lookback_weeks=4)
    assert view.timestamps.max() < cutoff and view.timestamps.min() >= cutoff - pd.Timedelta(weeks=4)
    with pytest.raises(LeakageError):
        assert_pre_event(panel, cutoff)  # the full panel reaches past the cut-off


def test_features_are_unchanged_by_post_cutoff_data():
    clean = _panel()
    poisoned_values = np.array(clean.values)
    cutoff = SPEC.onset - pd.Timedelta(hours=24)
    poisoned_values[clean.timestamps >= cutoff] = 1e7  # the event and everything after it
    poisoned = GridPanel(clean.timestamps, poisoned_values, clean.valid_hour, clean.cells)
    a = build_event_features(clean, SPEC, rhythm_weeks=4, history_weeks=6)
    b = build_event_features(poisoned, SPEC, rhythm_weeks=4, history_weeks=6)
    pd.testing.assert_frame_equal(a, b)
    assert a.attrs["cutoff"] == cutoff.isoformat()


def test_rhythm_features_reflect_constructed_patterns():
    view = pre_event_view(_panel(), SPEC.onset - pd.Timedelta(hours=24), 4)
    f = mobility_rhythm_features(view)
    assert f.loc["c3", "m_log_volume"] > f.loc["c0", "m_log_volume"] + 0.9  # 3x busier ~ +ln 3
    assert (f["m_weekend_ratio"] < -0.4).all()  # weekends at 0.6x
    assert f["m_entropy_workday"].between(0.8, 1.0).all()
    assert (f["m_lag24_autocorr"] > 0.8).all()


def test_gcj02_round_trip_and_beijing_offset():
    lon, lat = np.array([116.397, 115.6, 117.3]), np.array([39.908, 40.8, 39.6])
    glon, glat = wgs84_to_gcj02(lon, lat)
    east_km = (glon - lon) * 111.32 * np.cos(np.radians(lat))
    north_km = (glat - lat) * 110.574
    assert ((east_km > 0.3) & (east_km < 0.7)).all() and ((north_km > 0.05) & (north_km < 0.3)).all()
    wlon, wlat = gcj02_to_wgs84(glon, glat)
    assert np.allclose(wlon, lon, atol=1e-7) and np.allclose(wlat, lat, atol=1e-7)
    assert wgs84_to_gcj02(np.array([-0.1]), np.array([51.5]))[0][0] == -0.1  # no offset outside China


def test_cell_assigner_uses_gcj_offset():
    from urban_resilience.grid.static_features import CellAssigner

    cells = _cells(3)  # centres are GCJ-02
    assigner = CellAssigner(cells)
    wlon, wlat = gcj02_to_wgs84(cells["longitude"].to_numpy(), cells["latitude"].to_numpy())
    assert assigner.assign(wlon, wlat).tolist() == [0, 1, 2]
    # treating GCJ centres as if they were WGS-84 shifts them ~0.55 km: no longer within the cell radius
    assert (assigner.assign(cells["longitude"].to_numpy(), cells["latitude"].to_numpy()) != [0, 1, 2]).any()


def test_osm_road_and_poi_features_from_synthetic_extracts(tmp_path):
    import json

    from urban_resilience.grid.osm_features import _landuse_class, poi_features, road_features

    cells = _cells(3)
    wlon, wlat = gcj02_to_wgs84(cells["longitude"].to_numpy(), cells["latitude"].to_numpy())
    # a 0.4 km primary road segment and a residential road, both centred on cell c0 (WGS-84 coordinates)
    roads = {
        "elements": [
            {
                "type": "way",
                "tags": {"highway": "primary"},
                "geometry": [{"lon": wlon[0] - 0.0024, "lat": wlat[0]}, {"lon": wlon[0] + 0.0023, "lat": wlat[0]}],
            },
            {
                "type": "way",
                "tags": {"highway": "residential"},
                "geometry": [{"lon": wlon[0], "lat": wlat[0] - 0.0018}, {"lon": wlon[0], "lat": wlat[0] + 0.0018}],
            },
            {
                "type": "way",
                "tags": {"highway": "footway"},
                "geometry": [{"lon": wlon[1] - 0.001, "lat": wlat[1]}, {"lon": wlon[1] + 0.001, "lat": wlat[1]}],
            },
        ]
    }
    road_path = tmp_path / "roads.json"
    road_path.write_text(json.dumps(roads), encoding="utf-8")
    r = road_features(cells, road_path)
    assert r.loc["c0", "b_osm_road_km_density"] > 1.0 and r.loc["c1", "b_osm_road_km_density"] == 0  # footway ignored
    assert 0.4 < r.loc["c0", "b_osm_major_road_share"] < 0.7
    pois = {
        "elements": [
            {"type": "node", "lon": wlon[2], "lat": wlat[2], "tags": {"amenity": "restaurant"}},
            {"type": "node", "lon": wlon[2], "lat": wlat[2], "tags": {"shop": "supermarket"}},
            {"type": "node", "lon": wlon[2], "lat": wlat[2], "tags": {"highway": "bus_stop"}},
        ]
    }
    poi_path = tmp_path / "poi.json"
    poi_path.write_text(json.dumps(pois), encoding="utf-8")
    p = poi_features(cells, poi_path)
    assert p.loc["c2", "b_osm_transit_stops"] == 1 and p.loc["c2", "b_osm_poi_log_count"] > 0
    assert p.loc["c2", "b_osm_poi_entropy"] > 0.6 and p.loc["c0", "b_osm_poi_log_count"] == 0
    assert _landuse_class({"leisure": "park"}) == "green" and _landuse_class({"building": "yes"}) is None


def test_euluc_class_shares_and_groups_from_synthetic_parcels():
    import geopandas as gpd
    from shapely.geometry import box

    from urban_resilience.grid.euluc_features import GROUPS, class_shares_by_cell

    cells = _cells(3)
    wlon, wlat = gcj02_to_wgs84(cells["longitude"].to_numpy(), cells["latitude"].to_numpy())
    half_lon, half_lat = 0.0029, 0.00224  # ~half of a 500 m cell
    # c0: left half residential, right half park; c1: fully industrial; c2: nothing mapped
    parcels = gpd.GeoDataFrame(
        {"cls": [0, 10, 3]},
        geometry=[
            box(wlon[0] - half_lon, wlat[0] - half_lat, wlon[0], wlat[0] + half_lat),
            box(wlon[0], wlat[0] - half_lat, wlon[0] + half_lon, wlat[0] + half_lat),
            box(wlon[1] - half_lon, wlat[1] - half_lat, wlon[1] + half_lon, wlat[1] + half_lat),
        ],
        crs="EPSG:4326",
    )
    shares = class_shares_by_cell(cells, parcels, resolution_deg=0.0002)
    assert abs(shares.loc["c0", 0] - shares.loc["c0", 10]) < 0.15 and shares.loc["c0", [0, 10]].sum() > 0.6
    assert shares.loc["c1", 3] > 0.6 and shares.loc["c2"].sum() == 0
    assert set(sum(GROUPS.values(), ())) == set(range(11))  # every class belongs to exactly one group
