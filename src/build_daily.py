"""Daily city-level and station-level tables for Delhi.

Usage: python -I build_daily.py <interim_dir>
Reads  delhi_hourly_long.parquet and era5_delhi_hourly.parquet from <interim_dir>.
Writes daily_city.parquet (one row per day) and daily_station.parquet (one row per station and day).

Conventions
- A station-day mean needs at least 18 valid hours; the city mean averages the valid station-day means
  and needs at least 10 stations.
- ERA5 hourly fields are averaged over the four 0.25 degree cells that cover Delhi before the daily
  aggregation. VC is the daily mean of hourly U10 * BLH (m2 s-1).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

MIN_HOURS, MIN_STATIONS = 18, 10
POLL = ["pm25", "pm10", "no2", "co", "o3", "so2", "nh3", "no"]
MET = ["at", "rh", "ws", "sr", "bp"]


def station_daily(long: pd.DataFrame) -> pd.DataFrame:
    long = long.copy()
    long["date"] = long["time"].dt.floor("D")
    long["hour"] = long["time"].dt.hour
    g = long.groupby(["station_id", "date"])
    out = g[POLL + MET].mean()
    cnt = g["pm25"].count().rename("pm25_hours")
    out = out.join(cnt)
    out.loc[out["pm25_hours"] < MIN_HOURS, "pm25"] = np.nan
    night = long[long["hour"] >= 18].groupby(["station_id", "date"])["pm25"].mean().rename("pm25_last6h")
    out = out.join(night)
    return out.reset_index()


def era5_daily(era: pd.DataFrame) -> pd.DataFrame:
    era = era.copy()
    rad = np.deg2rad(era["wind_direction_10m"])
    era["u"] = -era["wind_speed_10m"] * np.sin(rad)
    era["v"] = -era["wind_speed_10m"] * np.cos(rad)
    num = ["boundary_layer_height", "wind_speed_10m", "wind_speed_100m", "temperature_2m", "relative_humidity_2m",
           "dew_point_2m", "precipitation", "surface_pressure", "shortwave_radiation", "cloud_cover", "u", "v"]
    h = era.groupby("time")[num].mean()
    h["vc"] = h["wind_speed_10m"] * h["boundary_layer_height"]
    h["date"] = h.index.floor("D")
    h["hour"] = h.index.hour
    d = h.groupby("date").agg(
        blh_mean=("boundary_layer_height", "mean"), blh_min=("boundary_layer_height", "min"),
        blh_max=("boundary_layer_height", "max"), u10=("wind_speed_10m", "mean"), u100=("wind_speed_100m", "mean"),
        vc=("vc", "mean"), t2m=("temperature_2m", "mean"), t2m_max=("temperature_2m", "max"),
        t2m_min=("temperature_2m", "min"), rh=("relative_humidity_2m", "mean"), td=("dew_point_2m", "mean"),
        precip=("precipitation", "sum"), sp=("surface_pressure", "mean"), sw=("shortwave_radiation", "sum"),
        cloud=("cloud_cover", "mean"), u=("u", "mean"), v=("v", "mean"), n_hours=("temperature_2m", "count"),
        n_blh=("vc", "count"))
    night = h[(h["hour"] <= 6) | (h["hour"] >= 19)].groupby("date").agg(blh_night=("boundary_layer_height", "mean"),
                                                                          vc_night=("vc", "mean"))
    d = d.join(night)
    d["dtr"] = d["t2m_max"] - d["t2m_min"]
    # boundary-layer fields are missing in the archive for 2024-01-01..2024-07-01; blank only those columns
    blh_cols = ["blh_mean", "blh_min", "blh_max", "vc", "blh_night", "vc_night"]
    d.loc[d["n_blh"] < 24, blh_cols] = np.nan
    d.loc[d["n_hours"] < 24, :] = np.nan
    return d.drop(columns=["n_hours", "n_blh"]).add_prefix("era_")


def main(interim: Path):
    long = pd.read_parquet(interim / "delhi_hourly_long.parquet")
    long = long[long["time"] >= "2017-01-01"]
    st = station_daily(long)
    st.to_parquet(interim / "daily_station.parquet", index=False)
    valid = st[st["pm25"].notna()]
    city = valid.groupby("date").agg(pm25=("pm25", "mean"), pm25_std=("pm25", "std"), pm25_max=("pm25", "max"),
                                     n_stations=("pm25", "count"), pm25_last6h=("pm25_last6h", "mean"))
    city.loc[city["n_stations"] < MIN_STATIONS, ["pm25", "pm25_std", "pm25_max", "pm25_last6h"]] = np.nan
    others = st.groupby("date")[[c for c in POLL if c != "pm25"] + MET].mean()
    city = city.join(others, how="outer")
    filled = interim / "era5_delhi_hourly_filled.parquet"
    era = pd.read_parquet(filled if filled.exists() else interim / "era5_delhi_hourly.parquet")
    city = city.join(era5_daily(era), how="outer")
    city.index.name = "date"
    city = city.sort_index()
    city.to_parquet(interim / "daily_city.parquet")
    c = city[city.index >= "2018-01-01"]
    print("days", len(c), "valid pm25 days", int(c["pm25"].notna().sum()), "valid vc days", int(c["era_vc"].notna().sum()))
    print(c[["pm25", "n_stations", "era_blh_mean", "era_u10", "era_vc", "era_rh"]].describe().round(1).to_string())
    print("corr log pm25 vs log vc:", round(np.corrcoef(np.log(c["pm25"].dropna()),
                                                       np.log(c.loc[c["pm25"].notna(), "era_vc"].fillna(c["era_vc"].median())))[0, 1], 3))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
