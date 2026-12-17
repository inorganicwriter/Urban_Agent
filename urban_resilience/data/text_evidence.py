"""Text evidence for the mechanism agent: weather warnings and impact records (pre-registration addenda 9 and 10).

Two registered ledgers, in the fields of ``data/beijing_requests/data_request_spec.md``:

* **warnings** (sections 4) -- ``issue_time``, ``expire_or_cancel_time``, ``hazard_type``, ``severity_level``,
  ``scope_level``, ``affected_districts``, ``raw_text``, ... One row per warning. Only warnings **issued before the
  event's onset** reach the agent: they are what was known before the shock.
* **impacts** (section 5) -- ``event_date``, ``report_time``, ``clear_time``, ``district``, ``location_name``,
  ``lon``, ``lat``, ``crs``, ``impact_type``, ``water_depth_cm``, ``raw_text``, ... One row per waterlogging, road
  closure or transit stoppage. Records reported between the onset and the end of the analysis window are matched to
  the nearest area (within ``MAX_KM``) after converting their coordinates to GCJ-02, the Gaode grid's system.

``TextEvidence.context_for_area`` returns flat fields for the ``event_context`` tool. Impact records describe what
actually happened, so they are given to the agent only for real events, never for semi-synthetic pseudo-events (whose
activity changes are injected and unrelated to the real impacts); the external check (addendum 10) therefore marks
which policies saw them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import logging
from pathlib import Path
import re
from typing import Any, Dict, Iterable, List, Optional

import numpy as np
import pandas as pd

from urban_resilience.config import ProjectPaths
from urban_resilience.core.crs import wgs84_to_gcj02

logger = logging.getLogger(__name__)

TEXT_DIR = ProjectPaths.DATA_DIR / "beijing_sources" / "text"
WARNINGS_PATH = TEXT_DIR / "warnings.csv"
IMPACTS_PATH = TEXT_DIR / "impacts.csv"
TZ = "Asia/Shanghai"
MAX_KM = 1.0  # covers a 1 km cell (half-diagonal ~0.71 km) and adjacent road edges
MAX_ITEMS = 3
MAX_CHARS = 300
LEVELS = {"蓝": 1, "黄": 2, "橙": 3, "红": 4, "blue": 1, "yellow": 2, "orange": 3, "red": 4}
DISTRICTS = {
    "东城": "BJ_DONGCHENG",
    "西城": "BJ_XICHENG",
    "朝阳": "BJ_CHAOYANG",
    "丰台": "BJ_FENGTAI",
    "石景山": "BJ_SHIJINGSHAN",
    "海淀": "BJ_HAIDIAN",
    "门头沟": "BJ_MENTOUGOU",
    "房山": "BJ_FANGSHAN",
    "通州": "BJ_TONGZHOU",
    "顺义": "BJ_SHUNYI",
    "昌平": "BJ_CHANGPING",
    "大兴": "BJ_DAXING",
    "怀柔": "BJ_HUAIROU",
    "平谷": "BJ_PINGGU",
    "密云": "BJ_MIYUN",
    "延庆": "BJ_YANQING",
}
CITYWIDE = "ALL"


def district_code(name: Any) -> Optional[str]:
    """``海淀区`` / ``海淀`` / ``Haidian`` / ``BJ_HAIDIAN`` -> ``BJ_HAIDIAN``; ``全市`` / ``北京市`` -> ``ALL``."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    text = str(name).strip()
    if not text:
        return None
    if text.upper().startswith("BJ_"):
        return text.upper()
    if text in ("全市", "北京市", "北京", "市级", "all", "ALL"):
        return CITYWIDE
    text = text.replace("北京市", "")
    if text.endswith("区"):
        text = text[:-1]
    if text in DISTRICTS:
        return DISTRICTS[text]
    upper = f"BJ_{text.upper()}"
    return upper if upper in DISTRICTS.values() else None


def _district_list(value: Any) -> List[str]:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return []
    if isinstance(value, (list, tuple)):
        items = list(value)
    else:
        text = str(value).strip()
        try:
            parsed = json.loads(text)
            items = parsed if isinstance(parsed, list) else [parsed]
        except (json.JSONDecodeError, ValueError):
            items = re.split(r"[、,，;；/|\s]+", text)
    return [c for c in (district_code(i) for i in items) if c]


def _one_time(value: Any) -> pd.Timestamp:
    if value is None or (isinstance(value, float) and np.isnan(value)) or not str(value).strip():
        return pd.NaT
    try:
        ts = pd.Timestamp(value)
    except (ValueError, TypeError, OverflowError):
        return pd.NaT
    if ts is pd.NaT:
        return pd.NaT
    return ts.tz_localize(TZ, nonexistent="NaT", ambiguous="NaT") if ts.tzinfo is None else ts.tz_convert(TZ)


def _times(series: pd.Series, label: str = "time") -> pd.Series:
    """Local times (Asia/Shanghai) parsed value by value: one ledger may mix times with and without an offset (a
    whole-column parse turns the minority into NaT). Values given without an offset are local times. Values that do
    not parse become NaT and are counted in a warning, never dropped silently."""
    parsed = [_one_time(v) for v in series]
    out = pd.Series(pd.DatetimeIndex(parsed, tz=TZ) if parsed else pd.DatetimeIndex([], tz=TZ), index=series.index)
    given = series.map(lambda v: v is not None and not (isinstance(v, float) and np.isnan(v)) and bool(str(v).strip()))
    failed = int((given & out.isna()).sum())
    if failed:
        logger.warning("%d %s values could not be parsed (e.g. %r); those rows have no time", failed, label,
                       series[given & out.isna()].iloc[0])
    return out


def bd09_to_gcj02(lon, lat):
    """Converts Baidu BD-09 coordinates to GCJ-02."""
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    x, y = lon - 0.0065, lat - 0.006
    z = np.sqrt(x * x + y * y) - 0.00002 * np.sin(y * np.pi * 3000.0 / 180.0)
    theta = np.arctan2(y, x) - 0.000003 * np.cos(x * np.pi * 3000.0 / 180.0)
    return z * np.cos(theta), z * np.sin(theta)


CRS_NAMES = {
    "WGS84": "wgs",
    "EPSG:4326": "wgs",
    "EPSG4326": "wgs",
    "GCJ02": "gcj",
    "GCJ": "gcj",
    "BD09": "bd",
    "BD09LL": "bd",
    "BD": "bd",
}


def crs_kind(name: Any) -> Optional[str]:
    """``wgs`` / ``gcj`` / ``bd`` for the usual spellings (``WGS-84``, ``wgs 84``, ``GCJ-02``, ``bd-09ll``, ...)."""
    if name is None or (isinstance(name, float) and np.isnan(name)):
        return None
    return CRS_NAMES.get(re.sub(r"[\s_\-]", "", str(name)).upper())


def to_gcj02(lon, lat, crs: Iterable[Any]):
    """Converts per-row coordinates to GCJ-02 from WGS-84, GCJ-02 or BD-09.

    A row with coordinates but without a known system raises: guessing one would shift the record by about 0.5 km,
    enough to match it to the wrong 1 km area. Rows without coordinates stay NaN."""
    lon, lat = np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)
    crs = list(crs)
    kinds = np.asarray([crs_kind(c) for c in crs], dtype=object)
    located = np.isfinite(lon) & np.isfinite(lat)
    unknown = located & np.array([k is None for k in kinds], dtype=bool)
    if unknown.any():
        values = sorted({str(c) for c, u in zip(crs, unknown) if u})
        raise ValueError(
            f"{int(unknown.sum())} impact records have coordinates in an unknown system {values[:5]}: give crs as "
            "WGS-84, GCJ-02 or BD-09"
        )
    out_lon, out_lat = np.full_like(lon, np.nan), np.full_like(lat, np.nan)
    wgs, gcj, bd = (kinds == "wgs") & located, (kinds == "gcj") & located, (kinds == "bd") & located
    if wgs.any():
        out_lon[wgs], out_lat[wgs] = wgs84_to_gcj02(lon[wgs], lat[wgs])
    out_lon[gcj], out_lat[gcj] = lon[gcj], lat[gcj]
    if bd.any():
        out_lon[bd], out_lat[bd] = bd09_to_gcj02(lon[bd], lat[bd])
    return out_lon, out_lat


def _read(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        return pd.DataFrame()
    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return pd.DataFrame(data["records"] if isinstance(data, dict) and "records" in data else data)
    return pd.read_csv(path, encoding="utf-8-sig")


ROMAN_LEVELS = {"ⅳ": 1, "iv": 1, "ⅲ": 2, "iii": 2, "ⅱ": 3, "ii": 3, "ⅰ": 4, "i": 4}  # IV (blue) .. I (red)


def warning_level(value: Any) -> int:
    """1 (blue) .. 4 (red) from a colour (``暴雨黄色预警``, ``Red``), a number (``3``) or a grade (``Ⅲ级``); 0 if none."""
    text = str(value).strip().lower()
    colour = next((n for k, n in LEVELS.items() if k in text), 0)
    if colour:
        return colour
    if text in ("1", "2", "3", "4", "1.0", "2.0", "3.0", "4.0"):
        return int(float(text))
    grade = re.search(r"(iv|iii|ii|i|ⅳ|ⅲ|ⅱ|ⅰ)\s*级", text)
    return ROMAN_LEVELS[grade.group(1)] if grade else 0


def load_warnings(path: Path = WARNINGS_PATH) -> pd.DataFrame:
    """Reads the warning ledger and parses times, districts and severity levels."""
    frame = _read(path)
    if frame.empty:
        return frame
    frame = frame.copy()
    frame["issue_time"] = _times(frame["issue_time"], "warning issue_time")
    frame["expire_or_cancel_time"] = _times(
        frame.get("expire_or_cancel_time", pd.Series([None] * len(frame), index=frame.index)), "warning expire time"
    )
    districts = frame.get("affected_districts", pd.Series([None] * len(frame), index=frame.index)).map(_district_list)
    citywide = frame.get("scope_level", pd.Series("", index=frame.index)).astype(str).str.contains("市级")
    frame["districts"] = [d if d else ([CITYWIDE] if c else []) for d, c in zip(districts, citywide)]
    level = frame.get("severity_level", pd.Series("", index=frame.index)).astype(str)
    frame["level"] = level.map(warning_level).astype(float)
    return frame


def load_impacts(path: Path = IMPACTS_PATH) -> pd.DataFrame:
    """Reads the impact ledger, parses report times and converts coordinates to GCJ-02."""
    frame = _read(path)
    if frame.empty:
        return frame
    frame = frame.copy()
    report = frame["report_time"] if "report_time" in frame else frame["event_date"]
    frame["report_time"] = _times(report, "impact report_time")
    frame["district_code"] = frame.get("district", pd.Series([None] * len(frame), index=frame.index)).map(district_code)
    if "crs" not in frame:
        raise ValueError(f"{path}: the impact ledger needs a crs column (WGS-84, GCJ-02 or BD-09) for lon/lat")
    frame["lon_gcj"], frame["lat_gcj"] = to_gcj02(
        pd.to_numeric(frame["lon"], errors="coerce"), pd.to_numeric(frame["lat"], errors="coerce"), frame["crs"]
    )
    return frame


def _sha256(path: Path) -> Optional[str]:
    path = Path(path)
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def _short(text: Any) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    return text if len(text) <= MAX_CHARS else text[:MAX_CHARS] + "…"


@dataclass
class TextEvidence:
    """The two text ledgers and their hashes, with lookups by event, district and area."""

    warnings: pd.DataFrame = field(default_factory=pd.DataFrame)
    impacts: pd.DataFrame = field(default_factory=pd.DataFrame)
    sources: Dict[str, Optional[str]] = field(default_factory=dict)  # sha256 of the ledgers, for the run manifest

    @classmethod
    def load(cls, warnings_path: Path = WARNINGS_PATH, impacts_path: Path = IMPACTS_PATH) -> "TextEvidence":
        return cls(
            load_warnings(warnings_path),
            load_impacts(impacts_path),
            {"warnings_sha256": _sha256(warnings_path), "impacts_sha256": _sha256(impacts_path)},
        )

    @property
    def connected(self) -> bool:
        return not self.warnings.empty or not self.impacts.empty

    def warnings_before(self, onset: pd.Timestamp, district: Optional[str], lookback_hours: int = 72) -> pd.DataFrame:
        """Warnings issued before ``onset`` (within ``lookback_hours``), not cancelled before it, for the district."""
        if self.warnings.empty:
            return self.warnings
        onset = pd.Timestamp(onset).tz_convert(TZ)
        w = self.warnings
        keep = (w["issue_time"] < onset) & (w["issue_time"] >= onset - pd.Timedelta(hours=lookback_hours))
        keep &= w["expire_or_cancel_time"].isna() | (w["expire_or_cancel_time"] >= onset)
        keep &= w["districts"].map(lambda d: CITYWIDE in d or (district is not None and district in d))
        return w[keep].sort_values(["level", "issue_time"], ascending=[False, False])

    def impacts_by_area(self, onset: pd.Timestamp, window_end: pd.Timestamp, cells: pd.DataFrame) -> pd.DataFrame:
        """Impact records reported in [onset, window_end] with the nearest area (within ``MAX_KM``) as ``area_id``."""
        from scipy.spatial import cKDTree

        if self.impacts.empty:
            return pd.DataFrame(columns=["area_id"])
        onset, window_end = pd.Timestamp(onset).tz_convert(TZ), pd.Timestamp(window_end).tz_convert(TZ)
        i = self.impacts[(self.impacts["report_time"] >= onset) & (self.impacts["report_time"] <= window_end)]
        i = i[np.isfinite(i["lon_gcj"]) & np.isfinite(i["lat_gcj"])].copy()
        if i.empty or cells.empty:
            return i.assign(area_id=pd.Series(dtype=str))
        lat0 = float(cells["latitude"].mean())
        kx, ky = 111.32 * np.cos(np.radians(lat0)), 110.57

        def km(lon, lat):
            return np.c_[np.asarray(lon) * kx, np.asarray(lat) * ky]

        dist, idx = cKDTree(km(cells["longitude"], cells["latitude"])).query(
            km(i["lon_gcj"], i["lat_gcj"]), distance_upper_bound=MAX_KM
        )
        ids = np.asarray(cells.index, dtype=object)
        i["area_id"] = [str(ids[j]) if np.isfinite(d) else None for d, j in zip(dist, idx)]
        return i[i["area_id"].notna()]

    def context_for_area(
        self, onset: pd.Timestamp, district: Optional[str], area_impacts: Optional[pd.DataFrame] = None
    ) -> Dict[str, Any]:
        """Flat ``event_context`` fields for one area (text plus a few numbers)."""
        out: Dict[str, Any] = {}
        if not self.warnings.empty:
            w = self.warnings_before(onset, district)
            items = [
                f"[{r.issue_time:%Y-%m-%d %H:%M} {r.get('hazard_type', '')} {r.get('severity_level', '')}] "
                f"{_short(r.get('raw_text', ''))}"
                for _, r in w.head(MAX_ITEMS).iterrows()
            ]
            out["warning_text"] = " | ".join(items) if items else "no warning issued before onset for this district"
            out["warnings_before_onset"] = float(len(w))
            out["max_warning_level"] = float(w["level"].max()) if len(w) else 0.0
        if area_impacts is not None:
            a = area_impacts
            out["impact_records"] = float(len(a))
            if len(a):
                types = a.get("impact_type", pd.Series(dtype=str)).fillna("unknown").value_counts()
                out["impact_summary"] = ", ".join(f"{k}: {v}" for k, v in types.items())
                depth = pd.to_numeric(a.get("water_depth_cm", pd.Series(dtype=float)), errors="coerce")
                out["max_water_depth_cm"] = float(depth.max()) if depth.notna().any() else float("nan")
                text = a.get("raw_text", a.get("location_name", pd.Series(dtype=str))).dropna().astype(str)
                out["impact_text"] = " | ".join(_short(t) for t in text.head(MAX_ITEMS)) or "no text"
            else:
                out["impact_summary"] = "no impact record in this area"
        return out

    def contexts(
        self, onset: pd.Timestamp, window_end: pd.Timestamp, cells: pd.DataFrame, include_impacts: bool
    ) -> Dict[str, Dict[str, Any]]:
        """``context_for_area`` for every area of ``cells`` (index = area ids, columns incl. district, lon, lat)."""
        by_area: Dict[str, pd.DataFrame] = {}
        if include_impacts and not self.impacts.empty:
            matched = self.impacts_by_area(onset, window_end, cells)
            by_area = {str(k): g for k, g in matched.groupby("area_id")}
        empty = self.impacts.iloc[0:0] if include_impacts and not self.impacts.empty else None
        district = cells["district"] if "district" in cells else pd.Series(None, index=cells.index)
        return {str(a): self.context_for_area(onset, district.get(a), by_area.get(str(a), empty)) for a in cells.index}
