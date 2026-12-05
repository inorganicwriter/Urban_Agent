"""Demand redistribution during events (the "redundancy" dimension of 4R), from grid-pair OD flows.

For a window (event shock period or placebo) with label-only counterfactual pair flows ``B_ij`` and observed
``A_ij`` summed over the window, ``D_ij = A_ij - B_ij``:

* ``net_change``: sum(D) / sum(B) -- trips lost overall;
* ``reallocation``: (sum_i sum_j |D_ij| - sum_i |sum_j D_ij|) / sum(B) -- trips that changed destination beyond
  each origin's net change (0 under a proportional shock; noise alone also produces some, hence placebos);
* ``distance_change_km``: flow-weighted mean trip distance, observed minus expected (contraction < 0);
* ``local_share_change``: change in the share of trips no longer than ``local_km``.

The OD table is the registered top-30k pair subset, so these describe the strongest flows only.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List

import numpy as np
import pandas as pd

from urban_resilience.grid.baseline import counterfactual_baseline
from urban_resilience.grid.od import OdPanel
from urban_resilience.grid.panel import GridPanel
from urban_resilience.grid.response import EventSpec, placebo_specs

LOCAL_KM = 2.0


def od_pair_panel(od: OdPanel, inflow: GridPanel) -> tuple[GridPanel, pd.DataFrame]:
    """OD pairs as panel units (hour validity taken from the inflow panel) plus a pair table with distances."""
    coords = inflow.cells[["x_km", "y_km"]] if {"x_km", "y_km"} <= set(inflow.cells) else None
    pairs = pd.DataFrame({"origin": od.origins, "destination": od.destinations})
    pairs.index = pd.Index([f"p{k}" for k in range(len(pairs))], name="unit_id")
    if coords is not None:
        known = pairs["origin"].isin(coords.index) & pairs["destination"].isin(coords.index)
        pairs = pairs[known].copy()
        o = coords.loc[pairs["origin"]].to_numpy()
        d = coords.loc[pairs["destination"]].to_numpy()
        pairs["distance_km"] = np.hypot(*(o - d).T)
    valid = pd.Series(inflow.valid_hour, index=inflow.timestamps).reindex(od.timestamps).fillna(False).to_numpy()
    columns = [int(k[1:]) for k in pairs.index]
    values = np.asarray(od.flows[:, columns], dtype=np.float32)
    panel = GridPanel(od.timestamps, values, valid.astype(bool), pairs.assign(col=0, row=0))
    return panel, pairs


def window_metrics(
    panel: GridPanel,
    pairs: pd.DataFrame,
    spec: EventSpec,
    exclude_dates: Iterable[Any],
    weeks_before: int = 12,
    weeks_after: int = 6,
    min_obs: int = 2,
) -> Dict[str, float]:
    """Net change, reallocation, mean trip distance and local-trip share of OD flows in one window."""
    tz = panel.timestamps.tz
    baseline = counterfactual_baseline(
        panel, spec.onset, spec.shock_end, weeks_before, weeks_after, min_obs=min_obs, exclude_dates=exclude_dates
    )
    hours = pd.date_range(spec.onset, spec.shock_end, freq="h", inclusive="left").tz_convert(tz)
    rows = panel.timestamps.get_indexer(hours)
    if (rows < 0).any() or not panel.valid_hour[rows].all():
        return {"status": "window_invalid"}
    observed = np.asarray(panel.values[rows], dtype=float).sum(axis=0)
    expected_hourly = baseline.expected(hours)
    supported = np.isfinite(expected_hourly).all(axis=0) & np.isfinite(observed)
    expected = np.where(supported, expected_hourly.sum(axis=0), np.nan)
    keep = supported & (expected > 0)
    if keep.sum() < 100:
        return {"status": "baseline_unsupported", "pairs": int(keep.sum())}
    a, b = observed[keep], expected[keep]
    d = a - b
    sub = pairs.iloc[np.flatnonzero(keep)]
    by_origin = pd.Series(d).groupby(sub["origin"].to_numpy()).sum()
    total_b = b.sum()
    out = {
        "status": "ok",
        "pairs": int(keep.sum()),
        "expected_trips": float(total_b),
        "net_change": float(d.sum() / total_b),
        "reallocation": float((np.abs(d).sum() - np.abs(by_origin.to_numpy()).sum()) / total_b),
    }
    if "distance_km" in sub:
        dist = sub["distance_km"].to_numpy()
        out["distance_change_km"] = float((a * dist).sum() / a.sum() - (b * dist).sum() / b.sum())
        local = dist <= LOCAL_KM
        out["local_share_change"] = float(a[local].sum() / a.sum() - b[local].sum() / b.sum())
    return out


def redistribution_test(
    panel: GridPanel,
    pairs: pd.DataFrame,
    spec: EventSpec,
    exclude_dates: Iterable[Any],
    max_weeks: int = 10,
) -> Dict[str, Any]:
    """Event metrics versus the same metrics on same-day-type placebo windows."""
    exclude = {pd.Timestamp(x).date() for x in exclude_dates} | set(spec.window(panel.timestamps.tz).date)
    event = window_metrics(panel, pairs, spec, exclude)
    placebos: List[Dict[str, float]] = []
    for placebo in placebo_specs(panel, spec, exclude, max_weeks):
        m = window_metrics(panel, pairs, placebo, exclude)
        if m.get("status") == "ok":
            m["onset"] = placebo.onset.isoformat()
            placebos.append(m)
    result: Dict[str, Any] = {"event": spec.event_id, "event_metrics": event, "placebos": placebos}
    if event.get("status") == "ok" and placebos:
        for key in ("net_change", "reallocation", "distance_change_km", "local_share_change"):
            if key not in event:
                continue
            values = np.array([p[key] for p in placebos])
            sd = values.std(ddof=1) if len(values) > 1 else np.nan
            result[key] = {
                "event": event[key],
                "placebo_mean": float(values.mean()),
                "placebo_min": float(values.min()),
                "placebo_max": float(values.max()),
                "z": float((event[key] - values.mean()) / sd) if sd > 0 else np.nan,
                "n_placebo": len(values),
            }
    return result
