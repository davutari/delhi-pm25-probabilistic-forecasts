"""A station screen of the hourly PM2.5 values, written down before it was run
(results/revision2/details/t5_screen_protocol.txt, whose SHA-256 and time stamp are stored with the output).

S1 values <= 0 or > 1500 ug m-3 removed; S2 runs of >= 6 exactly equal consecutive hourly values at one station
removed; S3 values whose ratio to the network median of the hour is > 5 or < 0.2 removed when >= 10 stations report.
The city mean is rebuilt with the rules of build_daily.py (station-day mean of >= 18 hours, city mean of >= 10
stations); the same code without S1-S3 must reproduce data/interim/daily_city.parquet exactly. The stored chain
forecasts are then rescored against the screened city mean without refitting or recalibrating.
Writes results/revision2/details/parts/t5_screen.json and parts/t5_city_screened.parquet (daily values).
"""
import hashlib
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from sf_lib import (END, NWP_START, OUT, P, PARTS, TAUS, THR, allobs, cal, crps_from_quantiles, csi,  # noqa: E402
                    exceed_prob, hmf, in_period, month_ci, pstar, test_days, write_part)

PANEL = P / "data" / "interim" / "delhi_hourly_long.parquet"
CITY = P / "data" / "interim" / "daily_city.parquet"
PROTOCOL = OUT / "t5_screen_protocol.txt"
MIN_HOURS, MIN_STATIONS = 18, 10
LO, HI, RUN, NET_MIN, R_HI, R_LO = 0.0, 1500.0, 6, 10, 5.0, 0.2


def city_mean(d, col):
    """build_daily.station_daily and main restricted to PM2.5 (same groupings, dtypes and thresholds)."""
    g = d.groupby(["station_id", "date"])[col]
    st = pd.DataFrame({"pm25": g.mean(), "pm25_hours": g.count()})
    st.loc[st["pm25_hours"] < MIN_HOURS, "pm25"] = np.nan
    valid = st[st["pm25"].notna()].reset_index()
    city = valid.groupby("date").agg(pm25=("pm25", "mean"), n_stations=("pm25", "count"))
    city.loc[city["n_stations"] < MIN_STATIONS, "pm25"] = np.nan
    return city


def screen(d):
    x0 = d["pm25"].to_numpy()
    valid0 = np.isfinite(x0)
    # S1 range
    r1 = valid0 & ((x0 <= LO) | (x0 > HI))
    x1 = np.where(r1, np.nan, x0)
    # S2 runs of exactly equal consecutive hourly values at one station
    sid, t = d["station_id"].to_numpy(), d["time"].to_numpy()
    cont = np.zeros(len(d), bool)
    cont[1:] = ((sid[1:] == sid[:-1]) & ((t[1:] - t[:-1]) == np.timedelta64(1, "h"))
                & np.isfinite(x1[1:]) & np.isfinite(x1[:-1]) & (x1[1:] == x1[:-1]))
    run_id = np.cumsum(~cont)
    run_len = np.bincount(run_id)[run_id]
    r2 = np.isfinite(x1) & (run_len >= RUN)
    x2 = np.where(r2, np.nan, x1)
    # S3 ratio to the network median of the hour
    ok2 = np.isfinite(x2)
    tmp = pd.DataFrame({"time": d["time"].to_numpy()[ok2], "v": x2[ok2].astype(float)})
    agg = tmp.groupby("time")["v"].agg(["median", "count"])
    med = pd.Series(d["time"].to_numpy()).map(agg["median"]).to_numpy()
    cnt = pd.Series(d["time"].to_numpy()).map(agg["count"]).fillna(0).to_numpy()
    ratio = x2.astype(float) / med
    r3 = ok2 & (cnt >= NET_MIN) & ((ratio > R_HI) | (ratio < R_LO))
    x3 = np.where(r3, np.nan, x2)
    return x3.astype(d["pm25"].dtype), {"valid": valid0, "S1": r1, "S2": r2, "S3": r3,
                                        "hours_net_checked": ok2 & (cnt >= NET_MIN)}


def shares(flags, sel):
    v = flags["valid"] & sel
    n = int(v.sum())
    out = {"valid_hours": n}
    for k in ("S1", "S2", "S3"):
        out[f"removed_{k}"] = int((flags[k] & sel).sum())
        out[f"share_{k}_pct"] = 100 * out[f"removed_{k}"] / n
    tot = (flags["S1"] | flags["S2"] | flags["S3"]) & sel
    out["removed_total"] = int(tot.sum())
    out["share_total_pct"] = 100 * out["removed_total"] / n
    out["share_hours_net_checked_pct"] = 100 * int((flags["hours_net_checked"] & sel).sum()) / n
    return out


def rescore(ab, aa):
    """Stored chain forecasts scored against the city mean before (ab) and after (aa) the screen."""
    res = {}
    for h in (1, 2, 3):
        c = cal("log", h, "nwp")
        c = c[in_period(c["target"], NWP_START, END, None)].sort_values("issue").reset_index(drop=True)
        yb, ya = c["y"].to_numpy(), aa.reindex(c["target"]).to_numpy()
        assert np.allclose(yb, ab.reindex(c["target"]).to_numpy())
        q = c[[f"q{k}" for k in range(len(TAUS))]].to_numpy()
        both = np.isfinite(ya)
        cb, ca = crps_from_quantiles(yb[both], q[both], TAUS), crps_from_quantiles(ya[both], q[both], TAUS)
        tg = c["target"][both].reset_index(drop=True)
        r = {"crps": {"n": int(both.sum()), "n_lost": int((~both).sum()), "before": cb.mean(), "after": ca.mean(),
                      "change_pct": 100 * (ca.mean() / cb.mean() - 1),
                      "change_pct_ci": [100 * v for v in month_ci(lambda i: ca[i].mean() / cb[i].mean() - 1, tg)]}}
        t, pers_b = test_days("log", h, ab)
        ya_t = aa.reindex(t["target"]).to_numpy()
        pers_a = aa.reindex(t["issue"]).to_numpy()
        keep = np.isfinite(ya_t) & np.isfinite(pers_a)
        qt = t[[f"q{k}" for k in range(len(TAUS))]].to_numpy()
        yb_t = t["y"].to_numpy()
        tgk = t["target"][keep].reset_index(drop=True)
        for thr in THR:
            pc = exceed_prob(qt, TAUS, float(thr))
            w = pc >= pstar("log", h, thr)
            ob, oa = yb_t > thr, ya_t > thr
            Hb, Mb, Fb = hmf(ob, w)
            Hk, Mk, Fk = hmf(ob[keep], w[keep])
            Ha, Ma, Fa = hmf(oa[keep], w[keep])
            pb_, pa_ = pers_b > thr, pers_a > thr
            r[f"csi_{thr}"] = {
                "n_letter": int(len(t)), "n_both": int(keep.sum()),
                "letter_sample": {"hits": Hb, "misses": Mb, "false_alarms": Fb, "csi": csi(ob, w)},
                "before": {"hits": Hk, "misses": Mk, "false_alarms": Fk, "csi": csi(ob[keep], w[keep])},
                "after": {"hits": Ha, "misses": Ma, "false_alarms": Fa, "csi": csi(oa[keep], w[keep]),
                          "csi_ci": list(month_ci(lambda i: csi(oa[keep][i], w[keep][i]), tgk))},
                "d_csi_after_minus_before": csi(oa[keep], w[keep]) - csi(ob[keep], w[keep]),
                "d_csi_ci": list(month_ci(lambda i: csi(oa[keep][i], w[keep][i]) - csi(ob[keep][i], w[keep][i]), tgk)),
                "persistence_before": csi(ob[keep], pb_[keep]), "persistence_after": csi(oa[keep], pa_[keep]),
                "events_before": int(ob[keep].sum()), "events_after": int(oa[keep].sum())}
            print(f"h{h} {thr}: CSI chain {csi(ob[keep], w[keep]):.3f} -> {csi(oa[keep], w[keep]):.3f}; "
                  f"persistence {csi(ob[keep], pb_[keep]):.3f} -> {csi(oa[keep], pa_[keep]):.3f}", flush=True)
        print(f"h{h}: CRPS {cb.mean():.3f} -> {ca.mean():.3f} ({100 * (ca.mean() / cb.mean() - 1):+.2f} %)", flush=True)
        res[f"h{h}"] = r
    return res


def main():
    proto = PROTOCOL.read_bytes()
    t0 = time.time()
    d = pd.read_parquet(PANEL, columns=["time", "station_id", "pm25"])
    d = d[d["time"] >= "2017-01-01"].sort_values(["station_id", "time"]).reset_index(drop=True)
    d["date"] = d["time"].dt.floor("D")
    # check: the unscreened rebuild equals daily_city.parquet
    base = city_mean(d, "pm25")
    stored = pd.read_parquet(CITY)["pm25"]
    stored.index = pd.to_datetime(stored.index)
    b = base["pm25"].reindex(stored.index)
    same_nan = bool((b.isna() == stored.isna()).all())
    maxdiff = float(np.nanmax(np.abs(b.to_numpy(float) - stored.to_numpy(float))))
    print("unscreened rebuild vs daily_city: same missing days", same_nan, "max abs diff", maxdiff, flush=True)
    assert same_nan and maxdiff == 0.0
    x3, flags = screen(d)
    d["pm25_s"] = x3
    scr = city_mean(d, "pm25_s")
    test_sel = (d["time"] >= "2024-01-01").to_numpy() & (d["time"] < "2026-10-01").to_numpy()
    out = {"protocol_file": str(PROTOCOL.relative_to(P)), "protocol_sha256": hashlib.sha256(proto).hexdigest(),
           "protocol_written": proto.decode("utf-8").splitlines()[1],
           "label": "pre-specified screen (protocol written before the run); sensitivity analysis",
           "rebuild_check": {"same_missing_days": same_nan, "max_abs_diff": maxdiff, "days": int(len(stored))},
           "hours_all_from_2017": shares(flags, np.ones(len(d), bool)),
           "hours_test_2024_2026": shares(flags, test_sel),
           "stations": int(d["station_id"].nunique())}
    # removal by station (stations with the largest shares)
    rm = flags["S1"] | flags["S2"] | flags["S3"]
    bys = pd.DataFrame({"sid": d["station_id"], "valid": flags["valid"], "rm": rm}).groupby("sid").sum()
    bys["share_pct"] = 100 * bys["rm"] / bys["valid"]
    out["stations_top_removed_share"] = bys.sort_values("share_pct", ascending=False).head(5).round(3).reset_index().to_dict("records")
    # daily values
    ab = allobs()
    aa = scr["pm25"]
    aa.index = pd.to_datetime(aa.index)
    aa = aa[aa.index >= "2018-01-01"].dropna()
    daily = pd.DataFrame({"before": ab, "after": aa, "n_before": base["n_stations"], "n_after": scr["n_stations"]})
    daily.index.name = "date"
    daily.to_parquet(PARTS / "t5_city_screened.parquet")
    days = pd.date_range(NWP_START, END, freq="D")
    db, da = ab.reindex(days), aa.reindex(days)
    out["city_days"] = {"ifs_period_days": int(len(days)), "obs_before": int(db.notna().sum()),
                        "obs_after": int(da.notna().sum()),
                        "days_changed_gt_1pct": int((np.abs(da / db - 1) > 0.01).sum()),
                        "days_changed_gt_5pct": int((np.abs(da / db - 1) > 0.05).sum()),
                        "median_abs_change_pct": float(np.nanmedian(np.abs(da / db - 1)) * 100),
                        "max_abs_change_pct": float(np.nanmax(np.abs(da / db - 1)) * 100),
                        "mean_change_ugm3": float(np.nanmean(da - db))}
    for thr in THR:
        sb, sa = set(db.index[db > thr]), set(da.index[da > thr])
        out["city_days"][f"above_{thr}"] = {
            "before": len(sb), "after": len(sa),
            "leave": [str(x.date()) for x in sorted(sb - sa)], "enter": [str(x.date()) for x in sorted(sa - sb)],
            "leave_values": {str(x.date()): [float(db[x]), (None if np.isnan(da[x]) else float(da[x]))]
                             for x in sorted(sb - sa)},
            "enter_values": {str(x.date()): [float(db[x]) if np.isfinite(db[x]) else None, float(da[x])]
                             for x in sorted(sa - sb)}}
    nov = pd.date_range("2024-11-13", "2024-11-19", freq="D")
    out["nov_2024"] = {str(x.date()): {"before": float(ab.get(x, np.nan)), "after": float(aa.get(x, np.nan)),
                                       "n_before": int(base["n_stations"].get(x, 0)),
                                       "n_after": int(scr["n_stations"].get(x, 0))} for x in nov}
    out["rescoring"] = rescore(ab, aa)
    out["runtime_s"] = round(time.time() - t0, 1)
    for k in ("hours_all_from_2017", "hours_test_2024_2026"):
        print(k, {a: round(v, 3) if isinstance(v, float) else v for a, v in out[k].items()}, flush=True)
    print(out["city_days"], flush=True)
    print(out["nov_2024"], flush=True)
    write_part("t5_screen", out, "sf_t5_screen.py")


if __name__ == "__main__":
    main()
