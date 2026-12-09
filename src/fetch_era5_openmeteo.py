"""Download hourly ERA5 surface fields for the four 0.25 degree cells that cover Delhi (Open-Meteo archive API).

Usage: python -I fetch_era5_openmeteo.py <out_dir>
Times are Asia/Kolkata (IST), aligned with the CPCB station timestamps.
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

POINTS = {"sw": (28.50, 77.00), "se": (28.50, 77.25), "nw": (28.75, 77.00), "ne": (28.75, 77.25)}
VARS = ["boundary_layer_height", "wind_speed_10m", "wind_direction_10m", "wind_speed_100m", "temperature_2m",
        "relative_humidity_2m", "dew_point_2m", "precipitation", "surface_pressure", "shortwave_radiation", "cloud_cover"]


def fetch(lat, lon, start, end):
    params = {"latitude": lat, "longitude": lon, "start_date": start, "end_date": end, "hourly": ",".join(VARS),
              "models": "era5", "timezone": "Asia/Kolkata", "wind_speed_unit": "ms"}
    url = "https://archive-api.open-meteo.com/v1/archive?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(url, headers={"User-Agent": "era5-fetch/1.0 (academic study)"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def main(out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for name, (lat, lon) in POINTS.items():
        for start, end in [("2016-12-01", "2021-12-31"), ("2022-01-01", "2026-10-05")]:
            d = fetch(lat, lon, start, end)
            df = pd.DataFrame(d["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            df["cell"] = name
            df["grid_lat"], df["grid_lon"] = d["latitude"], d["longitude"]
            frames.append(df)
            print(name, start, end, len(df), "grid", d["latitude"], d["longitude"], flush=True)
            time.sleep(3)
    era = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["cell", "time"])
    era.to_parquet(out_dir / "era5_delhi_hourly.parquet", index=False)
    print("saved", len(era), "rows; null BLH fraction", round(era["boundary_layer_height"].isna().mean(), 4))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
