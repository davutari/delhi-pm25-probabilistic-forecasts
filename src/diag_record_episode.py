"""Record episode of 13 to 19 November 2024 (Discussion): ERA5 effective ventilation of each day as a percentile of
the October to February days of 2020 to 2023, with the exponent p of the transform selected for each lead time, and
MODIS detections in Punjab and Haryana from 1 to 19 November of every year in the archive.
Writes results/main/record_episode.json.  Usage: python src/diag_record_episode.py"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402

from common import INTERIM, RESULTS, load_hourly_matrices, ventilation  # noqa: E402

CASE = ("2024-11-13", "2024-11-19")
REF_YEARS = (2020, 2023)
WINTER = (10, 11, 12, 1, 2)


def main():
    theta = json.loads((RESULTS / "main" / "meta.json").read_text())["theta"]
    vc = load_hourly_matrices()["vc10"]
    out = {"case": list(CASE), "reference": f"October-February days of {REF_YEARS[0]}-{REF_YEARS[1]}, ERA5",
           "ventilation": {}, "fires_ph_1_19_november": {}}
    for h in ("1", "2", "3"):
        p = float(theta[h]["p"])
        v = ventilation(vc, p).dropna()
        ref = v[(v.index.year >= REF_YEARS[0]) & (v.index.year <= REF_YEARS[1]) & v.index.month.isin(WINTER)]
        case = v.loc[CASE[0]:CASE[1]]
        pct = {d.strftime("%Y-%m-%d"): round(100 * float((ref < x).mean()), 1) for d, x in case.items()}
        out["ventilation"][f"h{h}"] = {"p": round(p, 4), "n_reference_days": int(len(ref)), "percentiles": pct,
                                      "min": min(pct.values()), "max": max(pct.values())}
    fires = pd.read_parquet(INTERIM / "firms_daily.parquet")["fires_ph"]
    for y in sorted(set(fires.index.year)):
        w = fires.loc[f"{y}-11-01":f"{y}-11-19"]
        if len(w) == 19:
            out["fires_ph_1_19_november"][str(y)] = int(w.sum())
    c = out["fires_ph_1_19_november"]
    earlier = {y: n for y, n in c.items() if int(y) < 2024}
    out["fires_2024_below_every_earlier_year"] = all(c["2024"] < n for n in earlier.values())
    out["earlier_years"] = sorted(earlier)
    (RESULTS / "main" / "record_episode.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
