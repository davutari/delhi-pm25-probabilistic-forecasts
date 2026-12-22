"""Archived ECMWF IFS forecasts as the plain ("day 0") series and previous_day1-4.

Open-Meteo previous-runs API, the four Delhi cells and variables of fetch_nwp_previous_runs.py, IST time stamps,
2024-02-25 to 2026-12-16. Semantics, checked against single runs by check_run_provenance.py (2026-12-17): the
3-hourly UTC nodes of series s (0 = plain, s = previous_day s) come from the run initialised at the latest 6-hourly
time at or before the node time minus s days; hours between nodes are Catmull-Rom interpolations of the four
surrounding nodes; the value stamped IST H:00 is that of UTC H-5:00. build_ifs_clean_leads.py combines the series
into issue-time-clean leads.

Output: data/raw/revision_nwp/nwp_ifs_series0to4_hourly.parquet (long: time, cell, series 0..4, variables)
Usage: python -I src/revision/fetch_ifs_series.py
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import pandas as pd  # noqa: E402

from fetch_nwp_previous_runs import BASE_VARS, POINTS  # noqa: E402

ROOT = SRC.parent
RAW = ROOT / "data/raw/revision_nwp"
CHUNKS = [("2024-02-25", "2024-08-31"), ("2024-09-01", "2025-02-28"), ("2025-03-01", "2025-08-31"),
          ("2025-09-01", "2026-02-28"), ("2026-03-01", "2026-08-31"), ("2026-09-01", "2026-12-16")]
SUFFIX = {0: "", 1: "_previous_day1", 2: "_previous_day2", 3: "_previous_day3", 4: "_previous_day4"}


def fetch(lat, lon, start, end):
    hourly = [f"{v}{s}" for s in SUFFIX.values() for v in BASE_VARS]
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "hourly": ",".join(hourly),
              "models": "ecmwf_ifs025", "timezone": "Asia/Kolkata", "wind_speed_unit": "ms"}
    url = "https://previous-runs-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "nwp-fetch/1.0 (academic study)"})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            print("retry", attempt, str(e)[:100], flush=True)
            time.sleep(30 * (attempt + 1))
    raise RuntimeError("download failed")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, (lat, lon) in POINTS.items():
        for start, end in CHUNKS:
            js = fetch(lat, lon, start, end)
            df = pd.DataFrame(js["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            df["cell"] = name
            frames.append(df)
            print(name, start, end, len(df), "utc_offset", js.get("utc_offset_seconds"), flush=True)
            time.sleep(5)
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["cell", "time"])
    long = []
    for n, s in SUFFIX.items():
        cols = {f"{v}{s}": v for v in BASE_VARS}
        part = out[["time", "cell"] + list(cols)].rename(columns=cols)
        part["series"] = n
        long.append(part)
    long = pd.concat(long, ignore_index=True)
    long.to_parquet(RAW / "nwp_ifs_series0to4_hourly.parquet", index=False)
    print("written", len(long), "rows", long["time"].min(), long["time"].max(), flush=True)


if __name__ == "__main__":
    main()
