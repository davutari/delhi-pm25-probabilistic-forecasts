"""Download NASA FIRMS MODIS (collection 6.1) active-fire country files for India and aggregate daily fire
activity upwind of Delhi.

Usage: python -I fetch_firms.py <raw_dir> <interim_dir>
Writes <raw_dir>/modis_<year>_India.csv (untouched downloads) and <interim_dir>/firms_daily.parquet with
  fires_ph      daily count of detections with confidence >= 30 in the Punjab-Haryana box
  frp_ph        daily sum of fire radiative power (MW) in the same box
  fires_near    detections within 400 km of Delhi in the north-west sector (azimuth 225-360 degrees)
Dates are the acquisition dates in UTC; Terra and Aqua overpasses fall on the same IST calendar day.
"""
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

YEARS = range(2016, 2027)
URL = "https://firms.modaps.eosdis.nasa.gov/data/country/modis/{y}/modis_{y}_India.csv"
BOX = dict(lat_min=29.5, lat_max=32.6, lon_min=73.8, lon_max=77.6)
DELHI = (28.61, 77.21)


def download(raw: Path):
    raw.mkdir(parents=True, exist_ok=True)
    for y in YEARS:
        f = raw / f"modis_{y}_India.csv"
        if f.exists() and f.stat().st_size > 1000:
            continue
        req = urllib.request.Request(URL.format(y=y), headers={"User-Agent": "firms-fetch/1.0 (academic study)"})
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                f.write_bytes(r.read())
            print("downloaded", f.name, f.stat().st_size, flush=True)
        except Exception as e:  # noqa: BLE001
            print("failed", y, str(e)[:100], flush=True)
        time.sleep(10)


def haversine_km(lat, lon):
    la1, lo1 = np.deg2rad(DELHI[0]), np.deg2rad(DELHI[1])
    la2, lo2 = np.deg2rad(lat), np.deg2rad(lon)
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    dist = 2 * 6371.0 * np.arcsin(np.sqrt(a))
    az = np.rad2deg(np.arctan2(np.sin(lo2 - lo1) * np.cos(la2),
                               np.cos(la1) * np.sin(la2) - np.sin(la1) * np.cos(la2) * np.cos(lo2 - lo1))) % 360
    return dist, az


def aggregate(raw: Path, interim: Path):
    frames = []
    for f in sorted(raw.glob("modis_*_India.csv")):
        d = pd.read_csv(f, usecols=["latitude", "longitude", "acq_date", "confidence", "frp", "type"])
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d = d[(d["confidence"] >= 30) & (d["type"].isin([0]))].copy()
    d["date"] = pd.to_datetime(d["acq_date"])
    inbox = d["latitude"].between(BOX["lat_min"], BOX["lat_max"]) & d["longitude"].between(BOX["lon_min"],
                                                                                             BOX["lon_max"])
    dist, az = haversine_km(d["latitude"].to_numpy(), d["longitude"].to_numpy())
    near = (dist <= 400) & ((az >= 225) | (az == 0))
    days = pd.date_range("2016-01-01", d["date"].max(), freq="D")
    out = pd.DataFrame(index=days)
    out["fires_ph"] = d[inbox].groupby("date").size().reindex(days, fill_value=0)
    out["frp_ph"] = d[inbox].groupby("date")["frp"].sum().reindex(days, fill_value=0.0)
    out["fires_near"] = d[near].groupby("date").size().reindex(days, fill_value=0)
    out.index.name = "date"
    out.to_parquet(interim / "firms_daily.parquet")
    print("last date", d["date"].max().date(), "days", len(out))
    print(out.groupby(out.index.year)[["fires_ph", "fires_near"]].sum().to_string())


if __name__ == "__main__":
    raw_dir, interim_dir = Path(sys.argv[1]), Path(sys.argv[2])
    download(raw_dir)
    aggregate(raw_dir, interim_dir)
