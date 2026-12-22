"""Which ECMWF IFS run each hour of the Open-Meteo previous-runs series comes from, and which runs the
three lead schemes of build_ifs_clean_leads.py depend on.

Single runs of ecmwf_ifs025 (Open-Meteo single-runs API; runs are archived from about June 2026) are fetched for the
south-west Delhi cell, every 6 h from 00 UTC of D-1 to 18 UTC of D, 168 hourly values each, stamped at IST :30 (UTC
full hours). The rule under test, for series s (0 = plain series, s = previous_day s) at IST hour H of valid day V:
  u = V + H - 5 h is the UTC time the series value stands for (the series is stamped at IST H:00 = UTC H-5:30, but its
  values are those of the UTC full hour u);
  the 3-hourly UTC nodes t = 00, 03, ... come from the run initialised at the latest 6-hourly time at or before
  t - s days, at its valid time t;
  hours between nodes are Catmull-Rom (cubic Hermite) interpolations of the four surrounding nodes, tangents
  (p[i+1] - p[i-1]) / 2.
Hence, with issue time 18:30 UTC of D, the value at an off-node hour also depends on the run of the node after the
next. The script reports, per date and series, the absolute error of this reconstruction and of linear interpolation
against the stored series, and, from the rule, the latest run each scheme uses for each lead:
  hw    series n for IST 00-11 and series n+1 for IST 12-23 of day D+n   (primary, latest run 06 UTC of D)
  cons  series n+1 for all hours                                         (pessimistic, latest run 18 UTC of D-1)
  la    series n for all hours                                           (the submitted setting, look-ahead)
The 06 UTC run of D is disseminated by ECMWF about six hours after its nominal time, well before 18:30 UTC; the
12 UTC run is not complete before the issue time.

Usage:
  python -I src/revision/check_run_provenance.py fetch 2026-08-12 2026-11-20   (downloads; network)
  python -I src/revision/check_run_provenance.py check 2026-08-12 2026-11-20   (stored tables only)
Files: data/raw/revision_nwp/single_runs/runs_<YYYYMMDD>.csv, results/revision/run_provenance.json
"""
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "data/raw/revision_nwp/single_runs"
SERIES = ROOT / "data/raw/revision_nwp/nwp_ifs_series0to4_hourly.parquet"
OUT = ROOT / "results/revision/run_provenance.json"
CELL, LAT, LON = "sw", 28.50, 77.00
V = ["temperature_2m", "wind_speed_10m", "relative_humidity_2m"]
H3, H6, DAY = pd.Timedelta(hours=3), "6h", pd.Timedelta(days=1)
IST_RUN = pd.Timedelta(hours=5, minutes=30)   # single-run tables: UTC full hour + 5:30
IST_SER = pd.Timedelta(hours=5)               # series value at IST H:00 is that of UTC H-5:00 (see docstring)
SCHEMES = {"hw": lambda n, H: n if H < 12 else n + 1, "cons": lambda n, H: n + 1, "la": lambda n, H: n}


def fetch(D):
    frames = []
    for run in pd.date_range(D - DAY, D + pd.Timedelta(hours=18), freq=H6):
        p = {"latitude": LAT, "longitude": LON, "hourly": ",".join(V), "models": "ecmwf_ifs025",
             "timezone": "Asia/Kolkata", "wind_speed_unit": "ms", "run": run.strftime("%Y-%m-%dT%H:%M")}
        url = "https://single-runs-api.open-meteo.com/v1/forecast?" + urllib.parse.urlencode(p)
        req = urllib.request.Request(url, headers={"User-Agent": "nwp-fetch/1.0 (academic study)"})
        with urllib.request.urlopen(req, timeout=120) as r:
            df = pd.DataFrame(json.load(r)["hourly"])
        df["time"] = pd.to_datetime(df["time"])
        df["run"] = run
        frames.append(df)
        time.sleep(3)
    RUNS.mkdir(parents=True, exist_ok=True)
    pd.concat(frames).to_csv(RUNS / f"runs_{D:%Y%m%d}.csv", index=False)


def node_run(t, s):
    """Initialisation of the run that gives series s at UTC node t."""
    return (t - s * DAY).floor(H6)


def support(u):
    """UTC nodes the value at UTC time u depends on: the node itself, or the four Catmull-Rom nodes."""
    t0 = u.floor("3h")
    return [t0] if t0 == u else [t0 - H3, t0, t0 + H3, t0 + 2 * H3]


def reconstruct(R, s, u, kind):
    def node(t):
        run = node_run(t, s)
        if run not in R or t + IST_RUN not in R[run].index:
            return None
        return R[run].loc[t + IST_RUN].to_numpy(dtype=float)
    nodes = [node(t) for t in support(u)]
    if any(x is None for x in nodes):
        return None
    if len(nodes) == 1:
        return nodes[0]
    p0, p1, p2, p3 = nodes
    x = (u - u.floor("3h")) / H3
    if kind == "lin":
        return (1 - x) * p1 + x * p2
    m1, m2 = (p2 - p0) / 2, (p3 - p1) / 2
    return ((2 * x**3 - 3 * x**2 + 1) * p1 + (x**3 - 2 * x**2 + x) * m1 + (-2 * x**3 + 3 * x**2) * p2
            + (x**3 - x**2) * m2)


def check(dates):
    ser = pd.read_parquet(SERIES)
    ser = ser[ser["cell"] == CELL].set_index(["series", "time"])[V]
    res = {"rule_check": [], "schemes": {}}
    for D in dates:
        runs = pd.read_csv(RUNS / f"runs_{D:%Y%m%d}.csv", parse_dates=["time", "run"])
        R = {r: g.set_index("time")[V] for r, g in runs.groupby("run")}
        for s in range(5):
            Vday = D + s * DAY
            err = {"node": [], "cr": [], "lin": []}
            for H in range(24):
                u = Vday + pd.Timedelta(hours=H) - IST_SER
                key = (s, Vday + pd.Timedelta(hours=H))
                if key not in ser.index:
                    continue
                obs = ser.loc[key].to_numpy(dtype=float)
                cr, li = reconstruct(R, s, u, "cr"), reconstruct(R, s, u, "lin")
                if cr is None:
                    continue
                if len(support(u)) == 1:
                    err["node"].append(np.abs(cr - obs))
                else:
                    err["cr"].append(np.abs(cr - obs))
                    err["lin"].append(np.abs(li - obs))
            row = {"date": f"{D:%Y-%m-%d}", "series": s, "valid_day": f"{Vday:%Y-%m-%d}",
                   "n_node_hours": len(err["node"]), "n_between_hours": len(err["cr"])}
            for k in err:
                a = np.array(err[k]) if err[k] else np.full((1, len(V)), np.nan)
                row[f"{k}_max_abs"] = dict(zip(V, np.nanmax(a, axis=0).round(3).tolist()))
                row[f"{k}_mean_abs"] = dict(zip(V, np.nanmean(a, axis=0).round(3).tolist()))
            res["rule_check"].append(row)
            print(f"{D:%Y-%m-%d} series {s} valid {Vday:%m-%d}: nodes {row['n_node_hours']} max|e| "
                  f"{row['node_max_abs']}; between {row['n_between_hours']} mean|e| Catmull-Rom "
                  f"{row['cr_mean_abs']} linear {row['lin_mean_abs']}")
    # latest run each scheme depends on, from the rule, in hours after 00 UTC of the issue day D
    D0 = pd.Timestamp("2026-01-10")
    for name, fn in SCHEMES.items():
        per_lead = {}
        for n in range(4):
            latest = max(node_run(t, fn(n, H)) for H in range(24)
                         for t in support(D0 + n * DAY + pd.Timedelta(hours=H) - IST_SER))
            per_lead[n] = (latest - D0) / pd.Timedelta(hours=1)
        res["schemes"][name] = per_lead
        print(f"scheme {name}: latest run, hours after 00 UTC of the issue day, leads 0-3:", per_lead)
    assert all(v <= 6 for v in res["schemes"]["hw"].values()), "hw uses a run after 06 UTC of D"
    assert all(v <= -6 for v in res["schemes"]["cons"].values()), "cons uses a run after 18 UTC of D-1"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print("written", OUT)


if __name__ == "__main__":
    mode, dates = sys.argv[1], [pd.Timestamp(d) for d in sys.argv[2:]]
    for D in dates if mode == "fetch" else []:
        fetch(D)
    check(dates)
