"""Issue-time-clean footprints for the confirmations of exp_cams.py.

src/footprint.py unchanged in physics and parameters; only the wind source differs. Source 0 (hours of the issue
day D and earlier) is IFS previous_day1, source k (hours of day D+k, k = 1..3) is previous_day(k+1), from
data/raw/sprint_wind_grid (fetch_wind_grid_clean.py). The latest run inside any wind is 18 UTC of D-1.
The boundary-layer climatology stays the ERA5 2017-2023 one of footprint.py. Fires as in footprint.py.
Check: where the main study's nwp footprints exist, the old and clean features are correlated and printed.
Output: data/interim_sprint/footprint_clean_h{1,2,3}.parquet.
Usage: python -I src/sprint/footprint_clean.py
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
import footprint as fp  # noqa: E402

SPRINT = SRC.parent / "data" / "interim_sprint"


class CleanWinds(fp.Winds):
    def __init__(self):
        era = fp._grid_frame("era5")
        files = sorted((fp.RAW / "sprint_wind_grid").glob("ifs_*.parquet"))
        ifs = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        ifs["time"] = pd.to_datetime(ifs["time"])
        ifs = ifs.drop_duplicates(["time", "lat", "lon"])
        self.axis = pd.date_range(min(era["time"].min(), ifs["time"].min()), ifs["time"].max(), freq="h")
        self.t0_ns = np.int64(self.axis[0].value)
        shape = (4, len(self.axis), fp.NLAT, fp.NLON)
        self.U = np.full(shape, np.nan, np.float32)
        self.V = np.full(shape, np.nan, np.float32)
        self.P = np.full(shape, np.nan, np.float32)
        for k in (0, 1, 2, 3):
            n = k + 1
            self._put(ifs, k, f"wind_speed_100m_previous_day{n}", f"wind_direction_100m_previous_day{n}",
                      f"precipitation_previous_day{n}")
        self.blh_clim = self._blh_climatology(era)


def main():
    t0 = time.time()
    W = CleanWinds()
    fires = fp.load_fires(instrument="modis")
    edgar = fp.load_edgar()
    print(f"winds {W.axis[0]} .. {W.axis[-1]}, last FIRMS day {fires[2].date()}, {time.time() - t0:.0f} s", flush=True)
    for h in (1, 2, 3):
        targets = fp.available_targets(W, "nwp", h)
        out = fp.build("nwp", h, targets, W, fires, edgar)
        out.to_parquet(SPRINT / f"footprint_clean_h{h}.parquet")
        old = pd.read_parquet(fp.INTERIM / f"footprint_nwp_h{h}.parquet")
        j = out.join(old, rsuffix="_o", how="inner")
        r = {c: round(float(j[c].corr(j[c + "_o"])), 3) for c in ("fp_fire", "fp_anth", "fp_d24", "fp_rain72")}
        print(f"h={h}: {len(out)} days {targets[0].date()}..{targets[-1].date()}, valid "
              f"{out['fp_fire'].notna().mean():.3f}; r with main nwp footprints on {len(j)} days {r}, "
              f"{time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
