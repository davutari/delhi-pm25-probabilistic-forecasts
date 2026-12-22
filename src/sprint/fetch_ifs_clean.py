"""Archived ECMWF IFS forecasts available at issue, leads 0 to 3.

Run timing, checked on 2026-11-20/21 against single runs (single-runs API): the plain ("day 0") series at hour t
comes from the run initialised at or just before t (00/06/12/18 UTC), so for IST day D it includes the 12 and 18 UTC
runs of D, disseminated after the issue time (end of IST day D = 18:30 UTC). previous_dayN at hour t comes from
that run minus N days. Hence the issue-time-clean series for valid day D+n (n = 0..3, D = issue day) is
previous_day(n+1): its latest run is 18 UTC of D-1, disseminated about 01 UTC of D. Stored as "lead n".
Downloads previous_day1-4 for the four Delhi cells of fetch_nwp_previous_runs.py, 2024-02-25 to 2026-12-16
(Open-Meteo previous-runs API, IST). Then adds boundary-layer
height with the emulator of src/blh_emulator.py refitted exactly as there (ERA5 hours before 2024, same
parameters), and writes daily tables and hourly matrices per lead 0-3 with the definitions of build_nwp_daily.py.

Outputs: data/raw/sprint_nwp/nwp_ifs_clean_leads0to3_hourly.parquet,
         data/interim_sprint/nwp_daily_lead{0..3}.parquet and nwp_mats_lead{0..3}_{vc10,vc100,rh}.parquet.
Usage: python -I src/sprint/fetch_ifs_clean.py [--skip-download]
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from blh_emulator import FEATS, PARAMS, SURF, add_features  # noqa: E402
from build_daily import era5_daily  # noqa: E402
import common  # noqa: E402
from common import matrices_from_hourly  # noqa: E402

common.END = "2026-12-16"  # matrices_from_hourly cuts at the main study's END (2026-09-30) otherwise
from fetch_nwp_previous_runs import BASE_VARS, POINTS  # noqa: E402

ROOT = SRC.parent
RAW, OUT, INTERIM = ROOT / "data/raw/sprint_nwp", ROOT / "data/interim_sprint", ROOT / "data/interim"
CHUNKS = [("2024-02-25", "2024-08-31"), ("2024-09-01", "2025-02-28"), ("2025-03-01", "2025-08-31"),
          ("2025-09-01", "2026-02-28"), ("2026-03-01", "2026-08-31"), ("2026-09-01", "2026-12-16")]
SUFFIX = {0: "_previous_day1", 1: "_previous_day2", 2: "_previous_day3", 3: "_previous_day4"}  # clean lead n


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


def download():
    frames = []
    for name, (lat, lon) in POINTS.items():
        for start, end in CHUNKS:
            df = pd.DataFrame(fetch(lat, lon, start, end)["hourly"])
            df["time"] = pd.to_datetime(df["time"])
            df["cell"] = name
            frames.append(df)
            print(name, start, end, len(df), flush=True)
            time.sleep(5)
    out = pd.concat(frames, ignore_index=True).drop_duplicates(subset=["cell", "time"])
    long = []
    for n, s in SUFFIX.items():
        cols = {f"{v}{s}": v for v in BASE_VARS}
        part = out[["time", "cell"] + list(cols)].rename(columns=cols)
        part["lead_day"] = n
        long.append(part)
    long = pd.concat(long, ignore_index=True)
    long.to_parquet(RAW / "nwp_ifs_clean_leads0to3_hourly.parquet", index=False)
    return long


def main(skip=False):
    RAW.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    long = pd.read_parquet(RAW / "nwp_ifs_clean_leads0to3_hourly.parquet") if skip else download()
    era = add_features(pd.read_parquet(INTERIM / "era5_delhi_hourly.parquet"))
    have = era["boundary_layer_height"].notna() & (era["time"] < "2024-01-01")
    m = lgb.LGBMRegressor(**PARAMS).fit(era.loc[have, FEATS],
                                        np.log(era.loc[have, "boundary_layer_height"].clip(lower=10.0)))
    nwp = add_features(long, series_keys=("cell", "lead_day"))
    ok = nwp[FEATS[:-1]].notna().all(axis=1)
    nwp["boundary_layer_height"] = np.nan
    nwp.loc[ok, "boundary_layer_height"] = np.exp(m.predict(nwp.loc[ok, FEATS]))
    nwp = nwp[["time", "cell", "lead_day"] + SURF + ["wind_direction_10m", "boundary_layer_height"]]
    # check against the emulated leads 1-3 of the main study on their common hours
    old = pd.read_parquet(INTERIM / "nwp_ecmwf_ifs025_leads_hourly_blh.parquet")
    old["lead_day"] = old["lead_day"] - 1  # main-study lead n = previous_dayN = clean lead n-1
    j = old.merge(nwp, on=["time", "cell", "lead_day"], suffixes=("_o", "_n"))
    for v in ("wind_speed_10m", "boundary_layer_height"):
        a, b = j[f"{v}_o"], j[f"{v}_n"]
        k = a.notna() & b.notna()
        print(v, "common hours", int(k.sum()), "max abs diff", float((a[k] - b[k]).abs().max()))
    for n, part in nwp.groupby("lead_day"):
        part = part.drop(columns=["lead_day"])
        d = era5_daily(part)
        d.index.name = "date"
        d.to_parquet(OUT / f"nwp_daily_lead{n}.parquet")
        for k, mm in matrices_from_hourly(part).items():
            mm.columns = [str(c) for c in mm.columns]
            mm.to_parquet(OUT / f"nwp_mats_lead{n}_{k}.parquet")
        okd = d["era_vc"].notna()
        print("lead", n, "days with VC", int(okd.sum()), d.index[okd].min().date(), d.index[okd].max().date())


if __name__ == "__main__":
    main("--skip-download" in sys.argv)
