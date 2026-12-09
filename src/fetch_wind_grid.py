"""Download hourly winds on a coarse regional grid around Delhi for back-trajectory footprints (Open-Meteo).

Usage:
  python -I fetch_wind_grid.py era5 <out_dir> [season|rest|all]
  python -I fetch_wind_grid.py ifs  <out_dir> [season|rest|all]

Grid: latitudes 22..34 N and longitudes 68..88 E every 2 degrees, 77 points; every point is also on a later
1-degree grid, so the grid can be refined without downloading it again.
Times are UTC (timezone=GMT), unlike the Delhi files, which are IST: trajectories use the native model hours.
  era5: ERA5 wind at 100 m and 10 m, precipitation and boundary-layer height (archive API).
  ifs : archived ECMWF IFS 0.25 forecasts, wind at 100 m and precipitation at previous_day1..3 (previous-runs API,
        archive from 2024-03); previous_dayN at hour t comes from the run issued N days before the run that
        covers t, i.e. lead times of roughly 24N to 24N+24 hours, as in fetch_nwp_previous_runs.py.
Periods: 'season' fetches the October-February seasons first (all episodes of the study fall in them), 'rest' the
March-September parts, 'all' both. Each request holds up to 7 points and one period and is cached as one parquet
file, so the script resumes after an interruption. Pacing keeps the weighted call count (points x days/14 x
max(1, variables/10)) at about 4000 per hour, below the free-tier limits of 600 per minute, 5000 per hour and
10000 per day; HTTP 429 answers are waited out.
"""
import json
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

LATS = list(range(22, 35, 2))
LONS = list(range(68, 89, 2))
POINTS = [(la, lo) for la in LATS for lo in LONS]
BATCH = 7
RATE_PER_S = 4000 / 3600
UA = "wind-grid-fetch/1.0 (academic study)"

ERA5_VARS = ["wind_speed_100m", "wind_direction_100m", "wind_speed_10m", "wind_direction_10m", "precipitation",
             "boundary_layer_height"]
IFS_BASE = ["wind_speed_100m", "wind_direction_100m", "precipitation"]
IFS_VARS = [f"{v}_previous_day{n}" for n in (1, 2, 3) for v in IFS_BASE]


def month_end(y, m):
    return (date(y + (m == 12), m % 12 + 1, 1) - timedelta(days=1))


def periods(kind, which):
    """List of (label, start, end) in priority order."""
    seasons, rest = [], []
    if kind == "era5":
        for s in range(2017, 2026):  # season s = October s .. February s+1
            seasons.append((f"s{s}", date(s, 10, 1), month_end(s + 1, 2)))
        for y in range(2018, 2027):
            rest.append((f"r{y}", date(y, 3, 1), date(y, 9, 30)))
    else:
        for s in (2024, 2025):
            seasons.append((f"s{s}", date(s, 10, 1), month_end(s + 1, 2)))
        rest.append(("r2024", date(2024, 2, 25), date(2024, 9, 30)))
        for y in (2025, 2026):
            rest.append((f"r{y}", date(y, 3, 1), date(y, 9, 30)))
    return {"season": seasons, "rest": rest, "all": seasons + rest}[which]


def weight(n_points, start, end, n_vars):
    days = (end - start).days + 1
    return n_points * max(1.0, days / 14) * max(1.0, n_vars / 10)


def get(url):
    req = urllib.request.Request(url, headers={"User-Agent": UA})
    for attempt in range(40):
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", "replace")[:300]
            if e.code == 429:
                low = body.lower()
                wait = 3700 if "daily" in low else 700 if "hourly" in low else 75
                print(f"  429 ({body.strip()}), waiting {wait} s", flush=True)
                time.sleep(wait)
                continue
            print(f"  HTTP {e.code}: {body}", flush=True)
            time.sleep(30 * (attempt + 1))
        except Exception as e:  # noqa: BLE001
            print("  retry", attempt, str(e)[:120], flush=True)
            time.sleep(30 * (attempt + 1))
    raise RuntimeError("download failed")


def url_for(kind, pts, start, end):
    lat = ",".join(str(p[0]) for p in pts)
    lon = ",".join(str(p[1]) for p in pts)
    common = {"latitude": lat, "longitude": lon, "start_date": start.isoformat(), "end_date": end.isoformat(),
              "timezone": "GMT", "wind_speed_unit": "ms"}
    if kind == "era5":
        q = dict(common, hourly=",".join(ERA5_VARS), models="era5")
        return "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(q)
    q = dict(common, hourly=",".join(IFS_VARS), models="ecmwf_ifs025")
    return "https://previous-runs-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(q)


def main(kind, out_dir: Path, which="season"):
    out_dir.mkdir(parents=True, exist_ok=True)
    n_vars = len(ERA5_VARS if kind == "era5" else IFS_VARS)
    batches = [POINTS[i:i + BATCH] for i in range(0, len(POINTS), BATCH)]
    todo = [(lab, s, e, b, pts) for (lab, s, e) in periods(kind, which) for b, pts in enumerate(batches)]
    total_w = sum(weight(len(p), s, e, n_vars) for (_, s, e, _, p) in todo)
    print(f"{kind}: {len(todo)} requests, weighted calls about {total_w:.0f}", flush=True)
    done_w = 0.0
    for lab, s, e, b, pts in todo:
        f = out_dir / f"{kind}_{lab}_b{b:02d}.parquet"
        w = weight(len(pts), s, e, n_vars)
        if f.exists():
            continue
        t0 = time.time()
        d = get(url_for(kind, pts, s, e))
        items = d if isinstance(d, list) else [d]
        frames = []
        for (la, lo), it in zip(pts, items):
            df = pd.DataFrame(it["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            df["lat"], df["lon"] = la, lo
            df["grid_lat"], df["grid_lon"] = it["latitude"], it["longitude"]
            frames.append(df)
        out = pd.concat(frames, ignore_index=True)
        nn = out.drop(columns=["time", "lat", "lon", "grid_lat", "grid_lon"]).notna().mean()
        out.to_parquet(f, index=False)
        done_w += w
        print(f"{f.name}: {len(out)} rows, non-null min {nn.min():.3f} ({nn.idxmin()}), weight {w:.0f}, "
              f"done {done_w:.0f}/{total_w:.0f}", flush=True)
        time.sleep(max(0.0, w / RATE_PER_S - (time.time() - t0)))
    print("finished", kind, which, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], Path(sys.argv[2]), *(sys.argv[3:4]))
