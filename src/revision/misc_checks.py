"""Small diagnostics, for a results directory laid out like results/main.

(1)     fire data: last day of the FIRMS archive used, and the share of test target days whose fire features were
        filled by the day-of-year median (all test days, the forecast-driven days, October to February).
(2)     exponential tails: the share of forecast-driven forecasts whose P(C > 250 ug m-3) came from the upper tail
        (250 above the 0.95 quantile) with P >= 0.01, their mean probability against the observed frequency with a
        95 % calendar-month cluster interval; the same for the lower tail of P(C > 120) (120 below the 0.05 quantile).
(3)     network: stations with a valid PM2.5 day per year (median and range of the daily count), a core subset of
        stations valid on at least 75 % of the days of every year from 2018 to 2026, and the scores of the chain
        (forecast meteorology) against the core-subset city mean (days with at least 8 core stations) beside its
        scores against the target.
Usage: python -I src/revision/misc_checks.py <results dir>     Writes <dir>/misc_checks.json
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import END, NWP_START, TEST_START, WINTER, crps_from_quantiles, exceed_prob, in_period  # noqa: E402
from common import ROOT, load_city  # noqa: E402
from experiment import load_fires  # noqa: E402
from resample import month_ci  # noqa: E402


def csi(o, w):
    H = np.sum(o & w); M = np.sum(o & ~w); F = np.sum(~o & w)
    return H / (H + M + F) if H + M + F else np.nan


def main(main_dir):
    main_dir = Path(main_dir)
    taus = np.round(np.array(json.loads((main_dir / "meta.json").read_text())["taus"]), 3)
    levels = json.loads((main_dir / "warning_levels.json").read_text())
    out = {}
    city = load_city()
    # ------------------------------------------------------------------ fire data
    fi = load_fires(city.index)["fires_imputed"]
    real = fi[fi == 0]
    test = fi[(fi.index >= TEST_START) & (fi.index <= END)]
    nwp = fi[(fi.index >= NWP_START) & (fi.index <= END)]
    win = test[test.index.month.isin(WINTER)]
    out["fires"] = {"last_archive_day": str(real.index.max().date()),
                    "share_filled_test": round(float((test > 0).mean()), 4), "n_test": int(len(test)),
                    "share_filled_forecast_driven": round(float((nwp > 0).mean()), 4),
                    "share_filled_test_oct_feb": round(float((win > 0).mean()), 4), "n_test_oct_feb": int(len(win))}
    # ------------------------------------------------------------------ exponential tails
    tails = []
    for h in (1, 2, 3):
        cal = pd.read_parquet(main_dir / f"cal_log_h{h}_nwp_cqr_aci.parquet")
        cal = cal[in_period(cal["target"], NWP_START, END, None)].sort_values("issue").reset_index(drop=True)
        q = cal[[f"q{k}" for k in range(len(taus))]].to_numpy()
        y = cal["y"].to_numpy()
        for c, side in ((250, "upper"), (120, "lower")):
            p = exceed_prob(q, taus, c)
            tail = (c > q[:, -1]) & (p >= 0.01) if side == "upper" else (c < q[:, 0]) & (p <= 0.99)
            o = y > c
            rec = {"h": h, "threshold": c, "tail": side, "n": int(len(y)), "n_tail": int(tail.sum()),
                   "share_tail": round(float(tail.mean()), 4)}
            if tail.sum() >= 5:
                rec.update(mean_p=round(float(p[tail].mean()), 4), freq=round(float(o[tail].mean()), 4),
                           events=int(o[tail].sum()))
                lo, hi = month_ci(lambda i: o[i][tail[i]].mean() if tail[i].any() else np.nan, cal["target"])
                rec.update(freq_lo=round(lo, 4), freq_hi=round(hi, 4))
            tails.append(rec)
    out["tails"] = tails
    # ------------------------------------------------------------------ network
    st = pd.read_parquet(ROOT / "data/interim/daily_station.parquet")
    st["date"] = pd.to_datetime(st["date"])
    st = st[(st["date"] >= "2018-01-01") & (st["date"] <= END) & st["pm25"].notna()]
    per_year = st.groupby([st["date"].dt.year, "date"])["station_id"].nunique().groupby(level=0)
    out["stations_per_year"] = {int(y): {"median": float(g.median()), "min": int(g.min()), "max": int(g.max())}
                                for y, g in per_year}
    days_year = st.groupby(st["date"].dt.year)["date"].nunique()
    share = st.groupby([st["date"].dt.year, "station_id"]).size().unstack(0).div(days_year, axis=1).fillna(0)
    core = share.index[(share >= 0.75).all(axis=1)].tolist()
    cm = st[st["station_id"].isin(core)].groupby("date")["pm25"].agg(["mean", "count"])
    cm = cm[cm["count"] >= 8]["mean"]
    out["core"] = {"stations": [int(s) for s in core], "n_core": len(core), "days_with_core_mean": int(len(cm)),
                   "corr_with_target": round(float(np.corrcoef(cm, city["pm25"].reindex(cm.index))[0, 1]), 4)
                   if len(cm) else None}
    scores = []
    for h in (1, 2, 3):
        cal = pd.read_parquet(main_dir / f"cal_log_h{h}_nwp_cqr_aci.parquet")
        cal = cal[in_period(cal["target"], NWP_START, END, None)].sort_values("issue").reset_index(drop=True)
        yc = cm.reindex(cal["target"]).to_numpy()
        ok = np.isfinite(yc)
        q = cal[[f"q{k}" for k in range(len(taus))]].to_numpy()[ok]
        for name, y in (("target", cal["y"].to_numpy()[ok]), ("core", yc[ok])):
            r = {"h": h, "against": name, "n": int(ok.sum()), "crps": round(float(crps_from_quantiles(y, q, taus).mean()), 3),
                 "cov80": round(float(np.mean((y >= q[:, 1]) & (y <= q[:, -2]))), 4)}
            for c in (120, 250):
                w = exceed_prob(q, taus, c) >= levels[f"log_h{h}"][str(c)]
                r[f"csi_{c}"] = round(float(csi(y > c, w)), 4)
                r[f"events_{c}"] = int((y > c).sum())
            scores.append(r)
    out["core_scores"] = scores
    (main_dir / "misc_checks.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "core"}, indent=1)[:4000])
    print("core stations:", out["core"]["n_core"], "days:", out["core"]["days_with_core_mean"],
          "corr:", out["core"]["corr_with_target"])


if __name__ == "__main__":
    main(sys.argv[1])
