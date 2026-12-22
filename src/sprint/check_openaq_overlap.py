"""Compare OpenAQ hourly PM2.5 with the Kaggle CPCB compilation on the overlap (Aug-Sep 2026): time offset,
station agreement and city daily mean (build_daily rules: >= 18 h per station-day, >= 10 stations).
Usage: python -I src/sprint/check_openaq_overlap.py"""
from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
o = pd.read_csv(ROOT / "data/raw/openaq_fresh/pm25_hourly.csv", parse_dates=["time_local"])
o = o.rename(columns={"time_local": "time"})
k = pd.read_parquet(ROOT / "data/interim/delhi_hourly_long.parquet", columns=["time", "pm25", "station_id"])
k = k[k.time >= "2026-08-01"]
print("kaggle last hour", k.time.max(), " openaq range", o.time.min(), o.time.max())
out = {}
for lag in (-2, -1, 0, 1, 2):
    oo = o.assign(time=o.time + pd.Timedelta(hours=lag))
    m = k.merge(oo, on=["station_id", "time"], suffixes=("_k", "_o")).dropna(subset=["pm25_k", "pm25_o"])
    out[lag] = (len(m), float(np.corrcoef(m.pm25_k, m.pm25_o)[0, 1]), float((m.pm25_o - m.pm25_k).abs().median()))
    print("lag", lag, "n", len(m), "r %.4f" % out[lag][1], "median |diff| %.2f" % out[lag][2])
best = max(out, key=lambda l: out[l][1])
oo = o.assign(time=o.time + pd.Timedelta(hours=best))


def city(h):
    h = h.assign(date=h.time.dt.floor("D"))
    g = h.groupby(["station_id", "date"]).pm25.agg(["mean", "count"])
    g = g[g["count"] >= 18]["mean"].groupby("date").agg(["mean", "count"])
    return g[g["count"] >= 10]["mean"]


ck, co = city(k), city(oo)
j = pd.concat([ck.rename("kaggle"), co.rename("openaq")], axis=1).dropna()
rel = (j.openaq / j.kaggle - 1)
print("overlap city days", len(j), "r %.4f" % j.corr().iloc[0, 1], "mean rel diff %.4f" % rel.mean(),
      "max |rel| %.4f" % rel.abs().max())
fresh = co[co.index > ck.index.max()]
print("fresh city days", len(fresh), fresh.index.min(), fresh.index.max())
print(fresh.resample("MS").agg(["count", "mean"]))
json.dump({"lags": {str(a): b for a, b in out.items()}, "best_lag_h": best, "overlap_days": len(j),
           "overlap_r": float(j.corr().iloc[0, 1]), "overlap_mean_rel": float(rel.mean()),
           "overlap_max_abs_rel": float(rel.abs().max()), "fresh_days": len(fresh),
           "fresh_first": str(fresh.index.min().date()), "fresh_last": str(fresh.index.max().date())},
          open(ROOT / "results/sprint/openaq_overlap.json", "w"), indent=1)
