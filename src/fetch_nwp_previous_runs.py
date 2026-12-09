"""Download archived ECMWF IFS 0.25 degree forecasts at lead days 1-3 for the four Delhi cells
(Open-Meteo previous-runs API; archive starts 2024-03).

previous_dayN at hour t is the value forecast by the run issued N days before the run that covers t,
which corresponds to lead times of roughly 24N to 24N+24 hours; this is at least as old as the forecast an
operational system would have at the end of day D for target day D+N.

Usage: python -I fetch_nwp_previous_runs.py <out_dir>
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

POINTS = {"sw": (28.50, 77.00), "se": (28.50, 77.25), "nw": (28.75, 77.00), "ne": (28.75, 77.25)}
BASE_VARS = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "wind_speed_10m", "wind_direction_10m",
             "wind_speed_100m", "shortwave_radiation", "cloud_cover", "surface_pressure", "precipitation"]
LEADS = (1, 2, 3)
CHUNKS = [("2024-02-25", "2024-08-31"), ("2024-09-01", "2025-02-28"), ("2025-03-01", "2025-08-31"),
          ("2025-09-01", "2026-02-28"), ("2026-03-01", "2026-10-05")]


def fetch(lat, lon, start, end, model):
    hourly = [f"{v}_previous_day{n}" for n in LEADS for v in BASE_VARS]
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "hourly": ",".join(hourly),
              "models": model, "timezone": "Asia/Kolkata", "wind_speed_unit": "ms"}
    url = "https://previous-runs-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "nwp-fetch/1.0 (academic study)"})
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return json.load(r)
        except Exception as e:  # noqa: BLE001
            print("retry", attempt, str(e)[:100], flush=True)
            time.sleep(20 * (attempt + 1))
    raise RuntimeError("download failed")


def main(out_dir: Path, model: str = "ecmwf_ifs025"):
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, (lat, lon) in POINTS.items():
        for start, end in CHUNKS:
            d = fetch(lat, lon, start, end, model)
            df = pd.DataFrame(d["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            df["cell"] = name
            frames.append(df)
            nn = df.drop(columns=["time", "cell"]).notna().mean().mean()
            print(name, start, end, len(df), "grid", d["latitude"], d["longitude"], "non-null", round(nn, 3), flush=True)
            time.sleep(4)
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["cell", "time"])
    long = []
    for n in LEADS:
        cols = {f"{v}_previous_day{n}": v for v in BASE_VARS}
        part = out[["time", "cell"] + list(cols)].rename(columns=cols)
        part["lead_day"] = n
        long.append(part)
    long = pd.concat(long, ignore_index=True)
    long.to_parquet(out_dir / f"nwp_{model}_leads_hourly.parquet", index=False)
    print("saved", len(long), "rows")


if __name__ == "__main__":
    main(Path(sys.argv[1]), *(sys.argv[2:3]))
