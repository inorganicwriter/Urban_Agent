"""Expanded-coverage panel: raw-file layout, cleaning, time-only imputation, adaptive units."""

import h5py
import numpy as np
import pandas as pd
import pytest

from urban_resilience.grid.cells import load_grid_cells
from urban_resilience.grid.expanded import (
    RawInflowFile,
    _regular_rows,
    build_expanded_panel,
    scan_daily_medians,
    select_units,
)

STEP = 15 * 60_000_000_000
START, END = "2024-03-04", "2024-03-07"  # three days = 288 steps


def _coords(tmp_path):
    rows = []
    for c in range(4):
        for r in range(4):
            rows.append(
                {
                    "geoid_500": f"{210000 + 5 * c}_{110000 + 5 * r}",
                    "longitude": 116 + 0.0059 * c,
                    "latitude": 40 + 0.0045 * r,
                }
            )
    path = tmp_path / "coords.txt"
    pd.DataFrame(rows).to_csv(path, sep="\t", index=False)
    return path, [r["geoid_500"] for r in rows]


def _raw(tmp_path, ids, values, index):
    path = tmp_path / "raw.h5"
    half = len(ids) // 2
    with h5py.File(path, "w") as h:
        h["df/axis0"] = np.array([i.encode() for i in reversed(ids)])  # axis0 order differs from blocks
        h["df/axis1"] = index
        h["df/block0_items"] = np.array([i.encode() for i in ids[:half]])
        h["df/block0_values"] = values[:, :half]
        h["df/block1_items"] = np.array([i.encode() for i in ids[half:]])
        h["df/block1_values"] = values[:, half:]
    return RawInflowFile(path)


@pytest.fixture
def raw_setup(tmp_path):
    coords, ids = _coords(tmp_path)
    lo = pd.Timestamp(START).value
    index = lo + np.arange(288, dtype=np.int64) * STEP
    index = np.delete(index, [250])  # one absent step on day 3 (row missing); day 2 stays clean
    index = np.append(index, pd.Timestamp("2106-02-07").value)  # out-of-range junk row
    values = np.zeros((len(index), len(ids)))
    values[:, :4] = 100.0  # 4 busy cells (column 0)
    values[:, 4:8] = 1.0  # 4 sparse cells (column 1): ~96/day each
    values[:, 8:] = 0.0
    values[:, 8] = 0.6  # one very sparse cell
    values[10, 0] = -3.0  # invalid -> missing, interior short gap -> imputed
    values[40:50, 1] = np.nan  # long gap (10 steps > 4) -> stays missing
    return tmp_path, coords, ids, _raw(tmp_path, ids, values, index), index


def test_regular_rows_skip_junk_and_mark_absent(raw_setup):
    _, _, _, _, index = raw_setup
    rows = _regular_rows(index, pd.Timestamp(START), pd.Timestamp(END))
    assert len(rows) == 288 and rows[250] == -1 and rows[251] == 250
    assert (rows >= 0).sum() == 287


def test_select_units_keeps_busy_cells_and_blocks_sparse_ones(raw_setup):
    _, coords, ids, raw, _ = raw_setup
    medians = scan_daily_medians(raw, START, END)["median_daily"]
    cells = load_grid_cells(coords)
    units = select_units(medians, cells, threshold=300, block_factors=(2, 4))
    fine = units[units.unit_scale_m == 500]
    assert set(fine.cell_id) == set(ids[:4])
    sparse_units = units[units.unit_scale_m > 500]
    # each 1 km block of two sparse cells has ~192/day < 300, so they merge at 2 km (4 cells, ~384/day)
    assert set(sparse_units.unit_scale_m) == {2000}
    assert set(sparse_units.cell_id) >= set(ids[4:8])


def test_expanded_panel_imputes_short_gaps_only_and_sums_units(raw_setup):
    _, coords, ids, raw, _ = raw_setup
    medians = scan_daily_medians(raw, START, END)["median_daily"]
    units = select_units(medians, load_grid_cells(coords), threshold=300)
    panel, imputed = build_expanded_panel(
        raw, coords, units, gate_cell_ids=ids[:8], start=START, end=END, max_gap_steps=4, chunk_days=1
    )
    assert panel.values.shape == (72, units.unit_id.nunique())
    c0 = panel.cells.index.get_loc(ids[0])
    assert panel.values[2, c0] == pytest.approx(400.0)  # negative step at row 10 interpolated back to 100
    assert imputed[2, c0] == 1
    assert panel.values[62, c0] == pytest.approx(400.0) and imputed[62, c0] == 1  # absent step 250 imputed
    c1 = panel.cells.index.get_loc(ids[1])
    assert np.isnan(panel.values[10:12, c1]).all()  # 10-step gap is not imputed
    assert not panel.valid_hour[62]  # hour with an absent source step fails the gate (raw, pre-imputation)
    assert panel.valid_hour[0]
    block = units.loc[units.unit_scale_m == 2000, "unit_id"].iloc[0]
    members = units.loc[units.unit_id == block, "cell_id"]
    b = panel.cells.index.get_loc(block)
    assert panel.cells.loc[block, "member_count"] == len(members)
    assert panel.values[0, b] == pytest.approx(
        4 * sum(1.0 if m in ids[4:8] else (0.6 if m == ids[8] else 0.0) for m in members)
    )
    with pytest.raises(ValueError, match="Adaptive"):
        panel.aggregate(2)


def test_fill_short_gaps_skips_long_and_edge_runs():
    from urban_resilience.grid.expanded import fill_short_gaps

    x = np.arange(20, dtype=float)[:, None].repeat(2, axis=1)
    x[3:5, 0] = np.nan  # length 2 -> filled
    x[8:15, 0] = np.nan  # length 7 -> untouched entirely (pandas limit= would fill 4 of them)
    x[0:2, 1] = np.nan  # leading edge -> untouched
    out = fill_short_gaps(x, 4)
    assert np.allclose(out[3:5, 0], [3, 4])
    assert np.isnan(out[8:15, 0]).all()
    assert np.isnan(out[0:2, 1]).all() and out[5, 1] == 5
