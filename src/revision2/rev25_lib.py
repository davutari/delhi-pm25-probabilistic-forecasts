"""Latency of the issue-day station feed: code shared by the rev25_* scripts.

The chain (LightGBM-log, CQR + ACI with eta 0.01, IFS meteorology at issue: setting hw of src/revision/exp_clean.py)
is refitted on the complete archive, exactly as exp_clean.py and exp_main.py fit it, and its forecasts are reissued
with the station inputs of the issue day D built from a truncated hourly feed. Only day D is truncated; days D-1 and
earlier are complete, and the training data are the complete archive.

Hour stamps. The panel's `time` is the CPCB `Timestamp` parsed without a time zone (local time, IST); every day has
the stamps 00:00 to 23:00 and build_daily.py assigns a stamp to the calendar day of its stamp. The stamp labels the
start of the averaging hour: the solar-radiation centroid of the mean diurnal cycle lies at stamp 11.8, as expected
for start-labelled hours with solar noon near 12:21 IST at 77.2 E (11.85; end-labelled hours would give 12.85), and
the station-year files run from 00:00 on 1 January to 23:00 on 31 December. Stamp 23 is the hour 23:00-24:00, which
ends at the issue time, 24:00 IST = 18:30 UTC.

Variants of the day-D station inputs:
  L0    complete day D, stamps 0-23 (build_daily.py): the stored chain, the harness
  L3    stamps 21-23 unavailable: a station-day needs 16 of the 21 stamps 0-20 (75 %, rounded up), the last-six-hour
        mean is the mean of stamps 15-20, a city day needs 10 valid stations as before
  L6    stamps 18-23 unavailable: 14 of the 18 stamps 0-17, last six hours = stamps 12-17, 10 stations
  MISS  no record of day D: every day-D station input missing (LightGBM's native missing-value handling); the
        three- and seven-day means then average the available earlier days, as the feature code does for a gap
Day-D station inputs of the learner (common.base_features): pm25_l0 (city mean), pm25_last6h_l0, pm25_std_l0,
pm25_max_l0, the city means of the other pollutants and of the station meteorology (*_l0), and pm25_ma3, pm25_ma7,
which include day D. The three- and seven-day means are recomputed with pandas' rolling mean on the complete
series with only day D replaced, so that they equal the stored features bit for bit when nothing is truncated.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "4"  # at most four threads for the numerical libraries

import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
for _p in (SRC, SRC / "revision"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from common import END, INTERIM, MET_OBS, POLL_OBS, START  # noqa: E402

HW = ROOT / "results" / "revision" / "hw"
MAIN = ROOT / "results" / "main"
OUT = ROOT / "results" / "revision2" / "latency"

POLL = ["pm25", "pm10", "no2", "co", "o3", "so2", "nh3", "no"]   # build_daily.POLL
MET = ["at", "rh", "ws", "sr", "bp"]                              # build_daily.MET
MIN_STATIONS = 10                                                 # build_daily.MIN_STATIONS
VARIANTS = {"L0": 0, "L3": 3, "L6": 6, "MISS": None}             # hours lost before the issue; None: no record
DAYD_COLS = (["pm25_l0", "pm25_last6h_l0", "pm25_std_l0", "pm25_max_l0"] + [f"{v}_l0" for v in POLL_OBS + MET_OBS]
             + ["pm25_ma3", "pm25_ma7"])
YEARS = (2023, 2024, 2025, 2026)   # 2023: ERA5-driven forecasts whose scores set the CQR offsets of 2024
LEADS = (1, 2, 3)
NWP_START = "2024-03-15"


def low_priority():
    """Below-normal priority for this process only; no other process is touched."""
    import psutil
    psutil.Process(os.getpid()).nice(psutil.BELOW_NORMAL_PRIORITY_CLASS if os.name == "nt" else 10)
    return "below normal (psutil)"


def min_hours(L):
    """Station-day completeness: 75 % of the available stamps, rounded up (18 of 24, 16 of 21, 14 of 18)."""
    return int(math.ceil(0.75 * (24 - L)))


def iter_stations(extra=()):
    """Hourly rows of one station at a time, in file order (the panel is sorted by station and time), from 2017 as
    build_daily.main; read by row group to keep the memory small. Every group mean of build_daily accumulates the
    rows of one station-day (or of one date over the station-days) in this order, so the station-wise computation
    gives the same numbers bit for bit."""
    import pyarrow.parquet as pq
    cols = ["time", "station_id"] + POLL + MET + [c for c in extra if c not in POLL + MET]
    pf = pq.ParquetFile(INTERIM / "delhi_hourly_long.parquet")
    pending = None

    def prep(g):
        g = g[g["time"] >= "2017-01-01"].copy()
        g["date"] = g["time"].dt.floor("D")
        g["hour"] = g["time"].dt.hour
        return g

    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=cols).to_pandas()
        if pending is not None:
            t = pd.concat([pending, t], ignore_index=True)
        last = t["station_id"].iloc[-1]
        done, pending = t[t["station_id"] != last], t[t["station_id"] == last]
        for sid in pd.unique(done["station_id"]):
            yield int(sid), prep(done[done["station_id"] == sid])
    if pending is not None and len(pending):
        yield int(pending["station_id"].iloc[0]), prep(pending)


def station_daily(long, L):
    """build_daily.station_daily on the stamps 0..23-L of every day; identical to it for L = 0."""
    n = 24 - L
    x = long if L == 0 else long[long["hour"] < n]
    g = x.groupby(["station_id", "date"])
    out = g[POLL + MET].mean()
    cnt = g["pm25"].count().rename("pm25_hours")
    out = out.join(cnt)
    out.loc[out["pm25_hours"] < min_hours(L), "pm25"] = np.nan
    night = x[x["hour"] >= n - 6].groupby(["station_id", "date"])["pm25"].mean().rename("pm25_last6h")
    out = out.join(night)
    return out.reset_index()


def city_daily(st):
    """City-day station columns as build_daily.main (before the ERA5 join)."""
    valid = st[st["pm25"].notna()]
    city = valid.groupby("date").agg(pm25=("pm25", "mean"), pm25_std=("pm25", "std"), pm25_max=("pm25", "max"),
                                     n_stations=("pm25", "count"), pm25_last6h=("pm25_last6h", "mean"))
    city.loc[city["n_stations"] < MIN_STATIONS, ["pm25", "pm25_std", "pm25_max", "pm25_last6h"]] = np.nan
    others = st.groupby("date")[[c for c in POLL if c != "pm25"] + MET].mean()
    return city.join(others, how="outer").sort_index()


def rolling_with_day(pm, pm_d, window, minp):
    """Rolling mean at every day D of the complete series `pm` with only day D replaced by pm_d[D]; pandas' online
    rolling sum depends on the history, so each day is recomputed from the start of the series."""
    v = pm.to_numpy()
    w = pm_d.to_numpy()
    out = np.empty(len(v))
    for i in range(len(v)):
        s = v[:i + 1].copy()
        s[i] = w[i]
        out[i] = pd.Series(s).rolling(window, min_periods=minp).mean().iloc[-1]
    return pd.Series(out, index=pm.index)


def dayd_table(city_v, pm):
    """Day-D inputs of one variant, indexed like common.load_city (START..END); city_v None: no record of day D."""
    idx = pm.index
    if city_v is None:
        city_v = pd.DataFrame(index=idx, columns=["pm25", "pm25_last6h", "pm25_std", "pm25_max", "n_stations"]
                              + POLL_OBS + MET_OBS, dtype="float32")
        city_v["n_stations"] = 0.0
    c = city_v.reindex(idx)
    t = pd.DataFrame(index=idx)
    t["pm25_l0"] = c["pm25"].astype("float32")
    t["pm25_last6h_l0"] = c["pm25_last6h"].astype("float32")
    t["pm25_std_l0"] = c["pm25_std"].astype("float32")
    t["pm25_max_l0"] = c["pm25_max"].astype("float32")
    for v in POLL_OBS + MET_OBS:
        t[f"{v}_l0"] = c[v].astype("float32")
    t["pm25_ma3"] = rolling_with_day(pm, t["pm25_l0"], 3, 2)
    t["pm25_ma7"] = rolling_with_day(pm, t["pm25_l0"], 7, 4)
    t["n_stations"] = c["n_stations"].fillna(0).astype(float)
    return t


def load_dayd():
    d = pd.read_parquet(OUT / "dayD_inputs.parquet")
    return {v: g.drop(columns="variant").set_index("date") for v, g in d.groupby("variant")}


def override(X, tab):
    """Feature matrix X (rows = issue days) with the day-D station inputs replaced by those of `tab`."""
    Xv = X.copy()
    t = tab.reindex(X.index)
    for c in DAYD_COLS:
        Xv[c] = t[c].to_numpy(dtype=X[c].dtype)
    return Xv


def same(a, b):
    """Bitwise equality of two numeric arrays, NaN equal to NaN."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    return a.shape == b.shape and bool(np.all((a == b) | (np.isnan(a) & np.isnan(b))))


def max_abs(a, b):
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    both = np.isnan(a) & np.isnan(b)
    if np.any(np.isnan(a) != np.isnan(b)):
        return float("inf")
    d = np.abs(a - b)[~both]
    return float(d.max()) if d.size else 0.0


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=1, default=_json_default), encoding="utf-8")


def _json_default(x):
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.floating):
        return None if not np.isfinite(x) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    if isinstance(x, pd.Timestamp):
        return x.strftime("%Y-%m-%d")
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def add_checks(rows, stage):
    """Append check rows (dicts with group, check, value, tol, ok) to OUT/checks.parquet, replacing the stage."""
    f = OUT / "checks.parquet"
    new = pd.DataFrame(rows)
    new["stage"] = stage
    if f.exists():
        old = pd.read_parquet(f)
        new = pd.concat([old[old["stage"] != stage], new], ignore_index=True)
    new.to_parquet(f, index=False)
    return new


__all__ = ["ROOT", "SRC", "HW", "MAIN", "OUT", "INTERIM", "START", "END", "POLL", "MET", "POLL_OBS", "MET_OBS",
           "VARIANTS", "DAYD_COLS", "YEARS", "LEADS", "NWP_START", "low_priority", "min_hours", "iter_stations",
           "station_daily", "city_daily", "rolling_with_day", "dayd_table", "load_dayd", "override", "same",
           "max_abs", "write_json", "add_checks"]
