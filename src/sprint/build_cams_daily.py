"""Daily CAMS PM2.5 forecast predictors from the monthly ADS files.

For issue day D (IST) the 00 UTC run of day D is used (it is disseminated about 10 UTC, before the end of the IST
issue day, when the observations of D are complete). Target day D+h (IST, 00-24 h IST = 18:30 UTC of the previous
day to 18:30 UTC) is covered by the 3-hourly leads 24(h-1)+21 ... 24h+18 h: eight values, averaged. The field is
the mean over the six 0.4 degree cells at 28.4 and 28.8 N, 76.8, 77.2 and 77.6 E (Delhi and its eastern and western
neighbours). Also written: the lead-0 to 18 h mean of run D (CAMS 'analysis-like' state of day D) for the
log-ratio arm. Values in ug m-3.

Output: data/interim/cams_daily.parquet, index issue day D, columns cams_h0 (D), cams_h1, cams_h2, cams_h3.
Usage: python -I src/sprint/build_cams_daily.py
"""
import tempfile
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[2]
RAW, OUT = ROOT / "data" / "raw" / "cams", ROOT / "data" / "interim" / "cams_daily.parquet"
LATS, LONS = (28.4, 28.8), (76.8, 77.2, 77.6)


def read_month(f):
    with zipfile.ZipFile(f) as z:
        name = [n for n in z.namelist() if n.endswith(".nc")][0]
        tmp = Path(tempfile.gettempdir()) / (f.stem + ".nc")
        tmp.write_bytes(z.read(name))
    with xr.open_dataset(tmp, decode_timedelta=False) as ds:
        d = ds.load()
    tmp.unlink()
    v = d["pm2p5"].sel(latitude=list(LATS), longitude=list(LONS), method="nearest").mean(["latitude", "longitude"])
    df = v.to_dataframe().reset_index()[["forecast_reference_time", "forecast_period", "pm2p5"]]
    df["pm2p5"] *= 1e9  # kg m-3 -> ug m-3
    return df


def main():
    df = pd.concat([read_month(f) for f in sorted(RAW.glob("cams_pm25_*.zip"))], ignore_index=True)
    df["issue"] = pd.to_datetime(df["forecast_reference_time"]).dt.floor("D")
    lead = df["forecast_period"].astype(float)
    out = {"cams_h0": df[(lead >= 0) & (lead <= 18)].groupby("issue")["pm2p5"].mean()}
    for h in (1, 2, 3):
        lo, hi = 24 * (h - 1) + 21, 24 * h + 18
        g = df[(lead >= lo) & (lead <= hi)].groupby("issue")["pm2p5"]
        m = g.mean().where(g.count() == 8)  # a target day needs all eight leads
        out[f"cams_h{h}"] = m
    res = pd.DataFrame(out).sort_index()
    res.index.name = "date"
    res.to_parquet(OUT)
    print(res.describe().round(1).to_string())
    print("issue days", len(res), res.index.min().date(), res.index.max().date(),
          "missing h3", int(res["cams_h3"].isna().sum()))


if __name__ == "__main__":
    main()
