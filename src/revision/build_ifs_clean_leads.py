"""Issue-time-clean IFS leads 0-3 from the series of fetch_ifs_series.py.

A forecast is issued at the end of IST day D, 18:30 UTC. The runs of 12 and 18 UTC of D are disseminated around or
after that time, so no value may depend on them. How the previous-runs series are made was checked on 2026-12-17
against single runs of 2026-08-11/12 and 2026-11-19/20 (check_run_provenance.py): the value labelled IST hour H is the
value of UTC hour H-5; the 3-hourly nodes (00, 03, ... UTC) of series s come from the latest run initialised at or
before the node's clock time s days earlier, and the hours between nodes are interpolated with a four-point cubic
Hermite (Catmull-Rom) stencil, which reproduced temperature within 0.02 degC and humidity within 0.1 % on average. An
hour between two nodes therefore depends on one node on each side as well: for series n on valid day D+n, every IST
hour up to 11 (UTC 06) uses only nodes up to UTC 09, i.e. runs up to 06 UTC of D, whereas IST hours 12 and 13 reach
the node of UTC 12, from the 12 UTC run of D, and later hours depend on it directly.

Schemes (lead n = valid IST day D+n, n = 0..3)
  hw    hour-wise: series n for IST hours 0-11 (runs up to 06 UTC of D) and series n+1 for IST hours 12-23 (runs of
        D-1). Lead 0 thus combines the plain series, runs up to 06 UTC of D, with previous_day1 from noon. Primary
        scheme.
  cons  conservative: series n+1 for all hours; the latest run is 18 UTC of D-1 (the scheme used with CAMS).
  la    look-ahead, diagnostic only: series n for all hours, the scheme used first (fetch_nwp_previous_runs
        with lead n = previous_day n), rebuilt from the same download so that it differs from hw and cons only in the
        scheme.
The composite hourly series per lead is built first, so that the daily features of the boundary-layer emulator
(daily minimum and range of temperature, cumulative radiation, daily mean wind and cloud) see only admissible
hours. Boundary-layer height then comes from the emulator of src/blh_emulator.py refitted exactly as in
fetch_ifs_clean.py (ERA5 hours before 2024, same parameters), and the daily tables and hourly matrices follow
build_nwp_daily.py.

Outputs: data/interim_revision/<scheme>/nwp_daily_lead{0..3}.parquet and nwp_mats_lead{0..3}_{vc10,vc100,rh}.parquet
Usage: python -I src/revision/build_ifs_clean_leads.py [hw,cons,la]
"""
import sys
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

ROOT = SRC.parent
RAW = ROOT / "data/raw/revision_nwp/nwp_ifs_series0to4_hourly.parquet"
INTERIM = ROOT / "data/interim"
OUT = ROOT / "data/interim_revision"
SWITCH_HOUR = 12  # first IST hour taken from series n+1 in the hour-wise scheme


def composite(series: pd.DataFrame, scheme: str) -> pd.DataFrame:
    parts = []
    hour = series["time"].dt.hour
    for n in range(4):
        if scheme == "hw":
            sel = ((series["series"] == n) & (hour < SWITCH_HOUR)) | ((series["series"] == n + 1) & (hour >= SWITCH_HOUR))
        elif scheme == "cons":
            sel = series["series"] == n + 1
        else:
            sel = series["series"] == n
        p = series[sel].drop(columns=["series"]).copy()
        p["lead_day"] = n
        parts.append(p)
    out = pd.concat(parts, ignore_index=True).sort_values(["lead_day", "cell", "time"])
    assert not out.duplicated(["lead_day", "cell", "time"]).any()
    return out


def main(schemes=("hw", "cons", "la")):
    series = pd.read_parquet(RAW)
    era = add_features(pd.read_parquet(INTERIM / "era5_delhi_hourly.parquet"))
    have = era["boundary_layer_height"].notna() & (era["time"] < "2024-01-01")
    m = lgb.LGBMRegressor(**PARAMS).fit(era.loc[have, FEATS],
                                        np.log(era.loc[have, "boundary_layer_height"].clip(lower=10.0)))
    for scheme in schemes:
        out_dir = OUT / scheme
        out_dir.mkdir(parents=True, exist_ok=True)
        nwp = add_features(composite(series, scheme), series_keys=("cell", "lead_day"))
        ok = nwp[FEATS[:-1]].notna().all(axis=1)
        nwp["boundary_layer_height"] = np.nan
        nwp.loc[ok, "boundary_layer_height"] = np.exp(m.predict(nwp.loc[ok, FEATS]))
        nwp = nwp[["time", "cell", "lead_day"] + SURF + ["wind_direction_10m", "boundary_layer_height"]]
        nwp.to_parquet(out_dir / "nwp_ifs_clean_hourly_blh.parquet", index=False)
        for n, part in nwp.groupby("lead_day"):
            part = part.drop(columns=["lead_day"])
            d = era5_daily(part)
            d.index.name = "date"
            d.to_parquet(out_dir / f"nwp_daily_lead{n}.parquet")
            for k, mm in matrices_from_hourly(part).items():
                mm.columns = [str(c) for c in mm.columns]
                mm.to_parquet(out_dir / f"nwp_mats_lead{n}_{k}.parquet")
            okd = d["era_vc"].notna()
            print(scheme, "lead", n, "days with VC", int(okd.sum()), d.index[okd].min().date(),
                  d.index[okd].max().date(), flush=True)


if __name__ == "__main__":
    main(tuple(sys.argv[1].split(",")) if len(sys.argv) > 1 else ("hw", "cons", "la"))
