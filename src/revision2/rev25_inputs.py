"""Delayed station feed, step 1: day-D station inputs of the four variants (rev25_lib.py) from the hourly CPCB panel.

Checks (stage 'inputs' of results/revision2/latency/checks.parquet), all bitwise:
  the station-day table of L0 equals data/interim/daily_station.parquet;
  the city-day station columns of L0 equal data/interim/daily_city.parquet;
  the day-D feature columns of L0 equal those of common.base_features on the stored city table.
Writes results/revision2/latency/dayD_inputs.parquet (variant, date, the day-D feature columns, n_stations) and
stamp_diagnostics.parquet (mean diurnal cycle by hour stamp, solar-radiation centroid, panel columns).

Usage: python -I -X utf8 src/revision2/rev25_inputs.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from rev25_lib import (DAYD_COLS, INTERIM, MET, OUT, POLL, VARIANTS, add_checks, city_daily, dayd_table,  # noqa: E402
                       iter_stations, low_priority, min_hours, same, station_daily)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def main():
    print("priority:", low_priority(), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    checks, cities, stations = [], {}, {}
    parts = {v: [] for v, L in VARIANTS.items() if L is not None}
    prof_sum, prof_cnt, sr_station = 0.0, 0.0, {}
    n_rows, minutes_nonzero, stamps = 0, 0, set()
    for sid, g in iter_stations():
        n_rows += len(g)
        minutes_nonzero += int((g["time"].dt.minute != 0).sum())
        stamps.update(g["hour"].unique().tolist())
        for v in parts:
            parts[v].append(station_daily(g, VARIANTS[v]))
        x = g[g["time"] >= "2018-01-01"]
        s = x.groupby("hour")[["sr", "o3", "at"]].agg(["sum", "count"])
        prof_sum = prof_sum + s.xs("sum", axis=1, level=1).astype(float).reindex(range(24)).fillna(0.0)
        prof_cnt = prof_cnt + s.xs("count", axis=1, level=1).astype(float).reindex(range(24)).fillna(0.0)
        sr_station[sid] = x.groupby("hour")["sr"].mean().reindex(range(24))
    print(f"panel rows from 2017: {n_rows:,}, {time.time() - t0:.0f} s", flush=True)
    for v, p in parts.items():
        st = pd.concat(p, ignore_index=True)
        stations[v] = st
        cities[v] = city_daily(st)
        print(f"{v}: station-days {len(st):,}, valid {int(st['pm25'].notna().sum()):,} "
              f"(min hours {min_hours(VARIANTS[v])}), {time.time() - t0:.0f} s", flush=True)
    # ---------------------------------------------------------------- L0 against the stored tables
    sd = pd.read_parquet(INTERIM / "daily_station.parquet")
    st = stations["L0"]
    ok_shape = len(sd) == len(st) and same(sd["station_id"], st["station_id"]) and \
        bool((sd["date"].to_numpy() == st["date"].to_numpy()).all())
    checks.append(dict(group="inputs", check="daily_station rows and keys", value=float(len(st)), tol=0.0,
                       ok=bool(ok_shape)))
    for c in POLL + MET + ["pm25_hours", "pm25_last6h"]:
        ok = ok_shape and same(sd[c], st[c]) and sd[c].dtype == st[c].dtype
        checks.append(dict(group="inputs", check=f"daily_station {c} bitwise", value=float(ok), tol=0.0, ok=bool(ok)))
    dc = pd.read_parquet(INTERIM / "daily_city.parquet")
    dc.index = pd.to_datetime(dc.index)
    cl = cities["L0"]
    common = dc.index.intersection(cl.index)
    for c in ["pm25", "pm25_std", "pm25_max", "n_stations", "pm25_last6h"] + [x for x in POLL if x != "pm25"] + MET:
        a, b = dc.loc[common, c], cl.loc[common, c]
        ok = same(a, b) and (c == "n_stations" or a.dtype == b.dtype)
        checks.append(dict(group="inputs", check=f"daily_city {c} bitwise on {len(common)} days", value=float(ok),
                           tol=0.0, ok=bool(ok)))
    only_dc = dc.index.difference(cl.index)
    only_dc = only_dc[(only_dc >= "2017-01-01") & dc.loc[only_dc, "pm25"].notna()]
    checks.append(dict(group="inputs", check="daily_city days with PM2.5 not rebuilt", value=float(len(only_dc)),
                       tol=0.0, ok=len(only_dc) == 0))
    # ---------------------------------------------------------------- day-D feature tables
    from common import base_features, load_city, load_hourly_matrices
    city = load_city()
    pm = city["pm25"]
    tabs = {}
    for v in VARIANTS:
        tabs[v] = dayd_table(cities.get(v), pm)
        print(f"{v}: day-D table built, {time.time() - t0:.0f} s", flush=True)
    X = base_features(city, load_hourly_matrices(), 1)
    for c in DAYD_COLS:
        ok = same(X[c], tabs["L0"][c]) and X[c].dtype == tabs["L0"][c].dtype
        checks.append(dict(group="inputs", check=f"base_features {c} bitwise (L0)", value=float(ok), tol=0.0,
                           ok=bool(ok)))
    frames = []
    for v, t in tabs.items():
        f = t.reset_index().rename(columns={"index": "date"})
        f.insert(0, "variant", v)
        frames.append(f)
    pd.concat(frames, ignore_index=True).to_parquet(OUT / "dayD_inputs.parquet", index=False)
    # ---------------------------------------------------------------- stamp convention and arrival record
    import pyarrow.parquet as pq
    raw_cols = pq.read_schema(INTERIM / "delhi_hourly_long.parquet").names
    prof = prof_sum / prof_cnt   # mean over all station-hours from 2018, by hour stamp
    w = prof["sr"].clip(lower=0)
    base = w[(w.index <= 4) | (w.index >= 21)].mean()
    w = (w - base).clip(lower=0)
    centroid = float((w.index * w).sum() / w.sum())
    cs = []
    for _, r in sr_station.items():
        r = r.clip(lower=0)
        r = (r - r[(r.index <= 4) | (r.index >= 21)].mean()).clip(lower=0)
        if r.sum() > 0:
            cs.append(float((r.index * r).sum() / r.sum()))
    diag = prof.rename_axis("hour").reset_index()
    diag["sr_centroid_stamp"] = centroid
    diag["sr_centroid_station_median"] = float(np.median(cs))
    diag["sr_centroid_station_q25"] = float(np.percentile(cs, 25))
    diag["sr_centroid_station_q75"] = float(np.percentile(cs, 75))
    diag["n_station_centroids"] = len(cs)
    diag["stamps_per_day"] = len(stamps)
    diag["minutes_nonzero"] = minutes_nonzero
    diag["panel_columns"] = ",".join(raw_cols)
    diag.to_parquet(OUT / "stamp_diagnostics.parquet", index=False)
    print(f"SR centroid stamp {centroid:.3f}; station median {np.median(cs):.3f}; panel columns {raw_cols}", flush=True)
    ck = add_checks(checks, "inputs")
    bad = ck[(ck["stage"] == "inputs") & ~ck["ok"]]
    print(f"inputs checks: {len(checks)}, failed {len(bad)}", flush=True)
    if len(bad):
        print(bad.to_string(index=False))
        sys.exit(1)
    print(f"done, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
