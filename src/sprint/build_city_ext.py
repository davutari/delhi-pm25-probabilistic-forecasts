"""City daily table extended to 2026-12-15 with the OpenAQ hourly data.

Hourly long table = Kaggle CPCB compilation up to 2026-09-30 23:00 + OpenAQ from 2026-10-01 00:00 (same stations,
same IST start-of-hour convention, checked in check_openaq_overlap.py). Before joining, each OpenAQ variable is
compared with the compilation on the Aug-Sep 2026 overlap (median ratio and correlation of matched hours) so that
a unit difference is caught; a variable whose median ratio lies outside 0.8-1.25 is rescaled by that ratio and
reported. Then the daily rules of build_daily.py (station_daily, >= 18 h, >= 10 stations) give the city table;
ERA5 columns are joined where they exist (none after the ERA5 file ends; the clean setting does not use them).
Output: data/interim_sprint/daily_city_ext.parquet and results/sprint/openaq_units.json.
Usage: python -I src/sprint/build_city_ext.py"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from build_daily import MET, MIN_STATIONS, POLL, era5_daily, station_daily  # noqa: E402

ROOT = SRC.parent
INTERIM, OUT, RAW = ROOT / "data/interim", ROOT / "data/interim_sprint", ROOT / "data/raw/openaq_fresh"
CUT = pd.Timestamp("2026-10-01")


def main():
    k = pd.read_parquet(INTERIM / "delhi_hourly_long.parquet")
    k = k[k["time"] >= "2017-01-01"]
    pm = pd.read_csv(RAW / "pm25_hourly.csv", parse_dates=["time_local"]).rename(
        columns={"time_local": "time", "pm25": "value"}).assign(var="pm25")
    ot = pd.read_csv(RAW / "other_hourly.csv", parse_dates=["time_local"]).rename(columns={"time_local": "time"})
    o = pd.concat([pm[["station_id", "var", "time", "value"]], ot], ignore_index=True)
    o = o.pivot_table(index=["station_id", "time"], columns="var", values="value", aggfunc="mean").reset_index()
    units = {}
    ov = k[k["time"] >= "2026-08-01"].merge(o, on=["station_id", "time"], suffixes=("_k", "_o"))
    for v in [c for c in o.columns if c not in ("station_id", "time")]:
        a, b = ov[f"{v}_k"], ov[f"{v}_o"]
        ok = a.notna() & b.notna() & (a > 0) & (b > 0)
        ratio = float((b[ok] / a[ok]).median()) if ok.sum() > 100 else float("nan")
        r = float(np.corrcoef(a[ok], b[ok])[0, 1]) if ok.sum() > 100 else float("nan")
        scale = 1.0 if (np.isnan(ratio) or 0.8 <= ratio <= 1.25) else 1.0 / ratio
        units[v] = {"n": int(ok.sum()), "median_ratio_openaq_to_kaggle": ratio, "r": r, "rescaled_by": scale}
        o[v] = o[v] * scale
    (ROOT / "results/sprint/openaq_units.json").write_text(json.dumps(units, indent=1))
    print(json.dumps(units, indent=1))
    long = pd.concat([k[k["time"] < CUT], o[o["time"] >= CUT]], ignore_index=True)
    st = station_daily(long)
    valid = st[st["pm25"].notna()]
    city = valid.groupby("date").agg(pm25=("pm25", "mean"), pm25_std=("pm25", "std"), pm25_max=("pm25", "max"),
                                     n_stations=("pm25", "count"), pm25_last6h=("pm25_last6h", "mean"))
    city.loc[city["n_stations"] < MIN_STATIONS, ["pm25", "pm25_std", "pm25_max", "pm25_last6h"]] = np.nan
    city = city.join(st.groupby("date")[[c for c in POLL if c != "pm25"] + MET].mean(), how="outer")
    filled = INTERIM / "era5_delhi_hourly_filled.parquet"
    city = city.join(era5_daily(pd.read_parquet(filled)), how="outer").sort_index()
    city.index.name = "date"
    old = pd.read_parquet(INTERIM / "daily_city.parquet")
    same = city.loc[:"2026-09-30", "pm25"].sub(old.loc[:"2026-09-30", "pm25"]).abs().max()
    print("max |pm25 - main table| up to 2026-09-30:", same)
    city.to_parquet(OUT / "daily_city_ext.parquet")
    f = city.loc[CUT:, ["pm25", "n_stations", "pm10", "no2", "at", "rh", "ws"]]
    print("fresh days with pm25", int(f["pm25"].notna().sum()), "of", len(f))
    print(f.describe().round(1).to_string())


if __name__ == "__main__":
    main()
