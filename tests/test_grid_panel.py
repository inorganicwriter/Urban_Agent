"""Grid-level data layer: panel construction, quality gating, multi-scale blocks, baselines, OD."""

from pathlib import Path

import h5py
import numpy as np
import pandas as pd
import pytest

from urban_resilience.grid import (
    GridPanel,
    build_inflow_panel,
    build_od_panel,
    decompose_log_ratio,
    hour_of_week_baseline,
    lattice_neighbours,
    load_grid_cells,
)

STEP_NS = 15 * 60_000_000_000


def _write_fixed_frame(path: Path, group: str, columns, start: str, values: np.ndarray) -> None:
    """Writes the pandas fixed-format layout read by the loaders (axis0 columns, axis1 ns index, block0)."""
    index = pd.Timestamp(start).value + np.arange(values.shape[0], dtype=np.int64) * STEP_NS
    with h5py.File(path, "w") as handle:
        handle[f"{group}/axis0"] = np.array([c.encode() for c in columns])
        handle[f"{group}/axis1"] = index
        handle[f"{group}/block0_values"] = values


@pytest.fixture
def grid_files(tmp_path):
    # 3x2 lattice, with the x-code jump seen at 117E (211700 -> 220000) between columns 1 and 2.
    xs, ys = [211695, 211700, 220000], [110500, 110505]
    rows = []
    for ci, x in enumerate(xs):
        for ri, y in enumerate(ys):
            rows.append({"geoid_500": f"{x}_{y}", "longitude": 116.99 + 0.0059 * ci, "latitude": 39.9 + 0.0045 * ri})
    coords = tmp_path / "coords.txt"
    pd.DataFrame(rows).to_csv(coords, sep="\t", index=False)
    cells = [r["geoid_500"] for r in rows]
    return tmp_path, coords, cells


def test_cells_use_code_rank_lattice_across_degree_jump(grid_files):
    _, coords, cells = grid_files
    frame = load_grid_cells(coords)
    assert sorted(frame["col"].unique()) == [0, 1, 2]
    assert sorted(frame["row"].unique()) == [0, 1]
    neighbours = lattice_neighbours(frame, queen=False)
    assert set(neighbours["211700_110500"]) == {"211695_110500", "220000_110500", "211700_110505"}
    with pytest.raises(ValueError, match="lack coordinates"):
        load_grid_cells(coords, cell_ids=["999_999"])


def test_inflow_panel_hourly_sums_gates_and_strict_nan(grid_files):
    tmp, coords, cells = grid_files
    steps = 2 + 4 * 6  # starts at :30, so the first two 15-minute rows belong to a partial hour
    values = np.full((steps, len(cells)), 10.0)
    values[2 + 4 * 1 + 1, 0] = -5.0  # invalid value -> cell-hour NaN, no imputation
    values[2 + 4 * 2 : 2 + 4 * 3, :4] = 0.0  # 4 of 6 cells inactive -> step ratio 0.33 < 0.5 -> invalid hour
    h5 = tmp / "inflow.h5"
    _write_fixed_frame(h5, "df", cells, "2024-05-20 07:30", values)
    panel = build_inflow_panel(
        h5,
        "df",
        coords,
        excluded_intervals=[{"start": "2024-05-20T12:00:00+08:00", "end": "2024-05-20T12:59:59+08:00"}],
    )
    assert panel.timestamps[0] == pd.Timestamp("2024-05-20 08:00", tz="Asia/Shanghai")
    assert panel.values.shape == (6, len(cells))
    assert panel.values[0, 0] == 40.0
    assert np.isnan(panel.values[1, 0]) and panel.values[1, 1] == 40.0
    assert panel.valid_hour.tolist() == [True, True, False, True, False, True]
    assert np.isnan(panel.masked()[2]).all()


def test_aggregate_blocks_sum_and_propagate_nan(grid_files):
    _, coords, cells = grid_files
    frame = load_grid_cells(coords, cell_ids=cells)
    ts = pd.date_range("2024-05-20", periods=3, freq="h", tz="Asia/Shanghai")
    vals = np.arange(18, dtype=np.float32).reshape(3, 6)
    vals[2, 0] = np.nan
    panel = GridPanel(ts, vals, np.ones(3, bool), frame)
    blocks = panel.aggregate(2)
    assert blocks.scale_m == 1000
    assert blocks.cells["member_count"].sum() == 6
    first = blocks.cells.index.get_loc("1000m_0_0")
    member_cols = [cells.index(c) for c in frame.index[(frame["col"] // 2 == 0) & (frame["row"] // 2 == 0)]]
    assert blocks.values[0, first] == pytest.approx(vals[0, member_cols].sum())
    assert np.isnan(blocks.values[2, first])  # one member NaN -> block NaN


def test_panel_save_load_roundtrip(grid_files, tmp_path):
    _, coords, cells = grid_files
    frame = load_grid_cells(coords, cell_ids=cells)
    ts = pd.date_range("2024-05-20", periods=4, freq="h", tz="Asia/Shanghai")
    panel = GridPanel(
        ts, np.random.default_rng(0).random((4, 6), dtype=np.float32), np.array([1, 0, 1, 1], bool), frame
    )
    loaded = GridPanel.load(panel.save(tmp_path / "p"))
    assert loaded.timestamps.equals(ts)
    assert np.allclose(loaded.values, panel.values) and (loaded.valid_hour == panel.valid_hour).all()
    assert list(loaded.cells.index) == cells


def _weekly_panel(grid_files, weeks=3):
    _, coords, cells = grid_files
    frame = load_grid_cells(coords, cell_ids=cells)
    ts = pd.date_range("2024-04-29", periods=168 * weeks, freq="h", tz="Asia/Shanghai")  # Monday start
    base = 100 + 50 * np.sin(np.arange(len(ts)) * 2 * np.pi / 24)
    vals = np.tile(base[:, None], (1, 6)).astype(np.float32)
    return GridPanel(ts, vals, np.ones(len(ts), bool), frame)


def test_baseline_uses_only_pre_cutoff_valid_non_holiday_hours(grid_files):
    panel = _weekly_panel(grid_files)
    cutoff = panel.timestamps[168 * 2]
    clean = hour_of_week_baseline(panel, cutoff, weeks=2, min_obs=1)
    poisoned_values = np.array(panel.values)
    poisoned_values[168 * 2 :] = 1e6  # after cut-off: must never be read
    poisoned_values[24:48] = 1e6  # an invalid day: must be skipped
    valid = panel.valid_hour.copy()
    valid[24:48] = False
    poisoned = GridPanel(panel.timestamps, poisoned_values, valid, panel.cells)
    guarded = hour_of_week_baseline(poisoned, cutoff, weeks=2, min_obs=1)
    assert np.allclose(clean.profile, guarded.profile)
    holiday = hour_of_week_baseline(panel, cutoff, weeks=2, min_obs=2, exclude_dates=[panel.timestamps[0].date()])
    assert np.isnan(holiday.profile[0]).all()  # Monday 00:00 now has a single observation (< min_obs)
    expected = clean.expected(panel.timestamps[168 * 2 :])
    assert np.allclose(expected, panel.values[168 * 2 :])


def test_city_factor_absorbs_uniform_shock_and_isolates_cell_deviation():
    expected = np.full((4, 5), 1000.0)
    observed = expected * 0.7  # citywide -30%
    observed[:, 2] *= 0.5  # one cell hit harder
    expected[:, 4] = 0.2  # unsupported cell
    parts = decompose_log_ratio(observed, expected, min_expected=1.0)
    assert np.isnan(parts.log_ratio[:, 4]).all()
    assert np.allclose(parts.city_factor, np.log(701 / 1001))
    assert np.allclose(parts.idiosyncratic[:, [0, 1, 3]], 0.0)
    assert (parts.idiosyncratic[:, 2] < -0.6).all()


def test_od_panel_hourly_pairs_and_partial_per_cell_sums(tmp_path):
    columns = ["A|B", "B|A", "A|Z"]  # Z is outside the unit set
    values = np.ones((8, 3))
    values[5, 1] = np.nan
    h5 = tmp_path / "od.h5"
    _write_fixed_frame(h5, "t", columns, "2024-01-01 00:00", values)
    od = build_od_panel(h5, "t", tmp_path / "od")
    assert od.flows.shape == (2, 3) and od.flows[0, 0] == 4.0 and np.isnan(od.flows[1, 1])
    per_cell = od.per_cell(["A", "B"])
    assert per_cell["od_outflow"][0].tolist() == [8.0, 4.0]  # A->B + A->Z, B->A
    assert per_cell["od_inflow"][0].tolist() == [4.0, 4.0]
    reloaded = type(od).load(od.save(tmp_path / "od"))
    assert reloaded.origins == ["A", "B", "A"] and np.allclose(np.nan_to_num(reloaded.flows), np.nan_to_num(od.flows))


def test_detect_weekday_level_shifts_flags_long_uniform_drops(grid_files):
    from urban_resilience.grid.build import detect_weekday_level_shifts

    _, coords, cells = grid_files
    frame = load_grid_cells(coords, cell_ids=cells)
    ts = pd.date_range("2024-03-04", periods=24 * 70, freq="h", tz="Asia/Shanghai")  # 10 weeks from a Monday
    vals = np.full((len(ts), 6), 100.0, dtype=np.float32)
    vals[ts.dayofweek >= 5] = 60.0  # ordinary weekends are lower and must not be flagged
    artifact = (ts >= pd.Timestamp("2024-04-01", tz=ts.tz)) & (ts < pd.Timestamp("2024-04-20", tz=ts.tz))
    vals[artifact] *= 0.6
    short_dip = (ts >= pd.Timestamp("2024-04-30", tz=ts.tz)) & (ts < pd.Timestamp("2024-05-02", tz=ts.tz))
    vals[short_dip] *= 0.5  # 2 days: a shock-like dip, too short to flag
    panel = GridPanel(ts, vals, np.ones(len(ts), bool), frame)
    runs = detect_weekday_level_shifts(panel)
    assert len(runs) == 1
    assert runs[0]["start"].startswith("2024-04-01") and runs[0]["end"].startswith("2024-04-19")
    assert runs[0]["weekdays_flagged"] == 15
