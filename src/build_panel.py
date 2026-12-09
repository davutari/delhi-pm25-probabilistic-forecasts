"""Build an hourly station panel from the CPCB Delhi station-year CSV files.

Usage: python -I build_panel.py <raw_dir> <out_dir>

Outputs
  <out_dir>/delhi_hourly_long.parquet   one row per station and hour, numeric columns
  <out_dir>/station_table.csv            station id, name, agency, first and last hour, PM2.5 completeness
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RENAME = {
    "PM2.5 (µg/m³)": "pm25", "PM10 (µg/m³)": "pm10", "NO (µg/m³)": "no", "NO2 (µg/m³)": "no2",
    "NOx (ppb)": "nox", "NH3 (µg/m³)": "nh3", "SO2 (µg/m³)": "so2", "CO (mg/m³)": "co",
    "Ozone (µg/m³)": "o3", "Benzene (µg/m³)": "benzene", "Toluene (µg/m³)": "toluene",
    "AT (°C)": "at", "RH (%)": "rh", "WS (m/s)": "ws", "WD (deg)": "wd", "RF (mm)": "rf",
    "SR (W/mt2)": "sr", "BP (mmHg)": "bp",
}
KEEP = list(RENAME.values())
FNAME = re.compile(r"site_(\d+)_(.+)_(CPCB|DPCC|IITM|IMD)_1Hr\.csv$")


def main(raw_dir: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    frames = []
    for f in sorted(raw_dir.glob("20[0-9][0-9]/site_*_1Hr.csv")):
        m = FNAME.search(f.name)
        if not m:
            print("skip", f.name)
            continue
        sid, name, agency = int(m.group(1)), m.group(2).replace("_Delhi", ""), m.group(3)
        df = pd.read_csv(f, na_values=["NA", "None", ""], low_memory=False)
        if df.empty:
            continue
        df = df.rename(columns=RENAME)
        for c in KEEP:
            if c not in df.columns:
                df[c] = np.nan
        df["time"] = pd.to_datetime(df["Timestamp"], errors="coerce")
        df = df.dropna(subset=["time"])
        df = df[["time"] + KEEP].copy()
        for c in KEEP:
            df[c] = pd.to_numeric(df[c], errors="coerce").astype("float32")
        df["station_id"] = sid
        frames.append(df)
        names = (sid, name, agency)
        frames[-1].attrs["meta"] = names
    meta = {}
    for f in sorted(raw_dir.glob("20[0-9][0-9]/site_*_1Hr.csv")):
        m = FNAME.search(f.name)
        if m:
            meta[int(m.group(1))] = (m.group(2).replace("_Delhi", ""), m.group(3))
    long = pd.concat(frames, ignore_index=True)
    dup = long.duplicated(subset=["station_id", "time"]).sum()
    long = long.drop_duplicates(subset=["station_id", "time"], keep="last")
    long = long.sort_values(["station_id", "time"]).reset_index(drop=True)
    long.to_parquet(out_dir / "delhi_hourly_long.parquet", index=False)
    rows = []
    for sid, g in long.groupby("station_id"):
        span_h = (g["time"].max() - g["time"].min()) / pd.Timedelta("1h") + 1
        rows.append({
            "station_id": sid, "name": meta[sid][0], "agency": meta[sid][1],
            "first": g["time"].min(), "last": g["time"].max(), "rows": len(g),
            "pm25_valid": int(g["pm25"].notna().sum()),
            "pm25_completeness_in_span": round(g["pm25"].notna().sum() / span_h, 3),
            "met_valid_ws": int(g["ws"].notna().sum()),
        })
    tab = pd.DataFrame(rows).sort_values("station_id")
    tab.to_csv(out_dir / "station_table.csv", index=False)
    print(f"rows {len(long):,}  stations {long.station_id.nunique()}  duplicates dropped {dup}")
    print(f"time range {long.time.min()} .. {long.time.max()}")
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(tab.to_string(index=False))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
