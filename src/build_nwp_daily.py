"""Daily tables and hourly matrices from archived ECMWF IFS forecasts at lead days 1-3, with the same
definitions as the ERA5 tables (build_daily.era5_daily, common.matrices_from_hourly).

Usage: python -I src/build_nwp_daily.py <interim_dir>
Reads  nwp_ecmwf_ifs025_leads_hourly_blh.parquet (BLH from the emulator)
Writes nwp_daily_lead{n}.parquet and nwp_mats_lead{n}_{vc10,vc100,rh}.parquet, indexed by valid date.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from build_daily import era5_daily  # noqa: E402
from common import matrices_from_hourly  # noqa: E402


def main(interim: Path):
    nwp = pd.read_parquet(interim / "nwp_ecmwf_ifs025_leads_hourly_blh.parquet")
    for n, part in nwp.groupby("lead_day"):
        part = part.drop(columns=["lead_day"])
        d = era5_daily(part)
        d.index.name = "date"
        d.to_parquet(interim / f"nwp_daily_lead{n}.parquet")
        mats = matrices_from_hourly(part)
        for k, m in mats.items():
            m.columns = [str(c) for c in m.columns]
            m.to_parquet(interim / f"nwp_mats_lead{n}_{k}.parquet")
        ok = d["era_vc"].notna()
        print(f"lead {n}: {ok.sum()} complete days, {d.index[ok].min().date()} .. {d.index[ok].max().date()}")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
