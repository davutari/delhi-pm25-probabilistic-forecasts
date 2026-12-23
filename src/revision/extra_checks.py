"""Further checks, for a results directory laid out like results/main.

(1)     trade-off of the warning rule P(C > c) >= p across the grid of levels p = 0.05..0.85 under forecast
        meteorology (days with an observation on the issue day, as warn_scores.py): hits, misses, false alarms,
        POD, FAR, CSI and warnings per test winter for c = 120 and 250 ug m-3 and leads 1 to 3, with the level chosen
        on the validation years marked.                                         -> <dir>/tradeoff.csv
(2)     three consecutive severe days: events, distinct episodes (runs of consecutive issue days), mean probability
        of independence and of the Gaussian copula against the observed frequency, the change of the Brier score
        of the event and of the variogram score, with calendar-month cluster intervals. Needs
        <dir>/episodes/daily_log_cqr_aci.parquet from exp_episodes.py.        -> <dir>/joint_episodes.json
(3)     the descriptive winter slope and R2 of log PM2.5 on log V(-0.1), October to February 2018 to 2023, with the
        10 m and the 100 m wind and floors VC0 = 25, 100 and 400 m2 s-1.
(4)     the error of the boundary-layer emulator (fitted before 2024) for daily log V at the exponents p selected
        for the leads and at p = -1, 0, 1, on the days from 2 July 2024 with ERA5 boundary-layer height, all days and
        October to February.
(5)     exploratory winter regression of daily log PM2.5 on log V of the same and the previous day, log PM2.5 of the
        previous day, log(1 + MODIS fire count) and month terms, 2018 to 2023, with HAC standard errors (lag 7).
                                                                                -> <dir>/vent_checks.json
Usage: python -I src/revision/extra_checks.py <results dir> [parts, default all: tradeoff,joint,vent]
"""
import json
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(SRC / "revision"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analyze_main import END, NWP_START, WINTER, exceed_prob, in_period  # noqa: E402
from common import INTERIM, RESULTS, load_city, load_hourly_matrices  # noqa: E402
from resample import month_ci  # noqa: E402

GRID = np.round(np.arange(0.05, 0.851, 0.05), 2)


def tradeoff(d):
    taus = np.array(json.loads((d / "meta.json").read_text())["taus"])
    levels = json.loads((d / "warning_levels.json").read_text())
    obs = load_city()["pm25"]
    rows = []
    for h in (1, 2, 3):
        cal = pd.read_parquet(d / f"cal_log_h{h}_nwp_cqr_aci.parquet")
        cal = cal[in_period(cal["target"], NWP_START, END, None)].sort_values("issue")
        pers = obs.reindex(cal["issue"]).to_numpy()
        cal = cal[np.isfinite(pers)].reset_index(drop=True)
        y = cal["y"].to_numpy()
        q = cal[[f"q{k}" for k in range(len(taus))]].to_numpy()
        tg = pd.DatetimeIndex(cal["target"])
        winters = len({(t.year if t.month >= 10 else t.year - 1) for t in tg[tg.month.isin(WINTER)]})
        for c in (120.0, 250.0):
            p = exceed_prob(q, taus, c)
            o = y > c
            chosen = float(levels[f"log_h{h}"][str(int(c))])
            for lev in GRID:
                w = p >= lev
                H, M, F = int(np.sum(o & w)), int(np.sum(o & ~w)), int(np.sum(~o & w))
                rows.append({"h": h, "threshold": int(c), "level": float(lev), "chosen": bool(abs(lev - chosen) < 1e-9),
                             "n": len(y), "events": int(o.sum()), "hits": H, "misses": M, "false_alarms": F,
                             "pod": H / (H + M) if H + M else np.nan, "far": F / (H + F) if H + F else np.nan,
                             "csi": H / (H + M + F) if H + M + F else np.nan,
                             "warnings_per_winter": (H + F) / winters if c == 250.0 else np.nan,
                             "winters": winters})
    t = pd.DataFrame(rows)
    t.to_csv(d / "tradeoff.csv", index=False)
    show = t[t["threshold"] == 250][["h", "level", "chosen", "hits", "misses", "false_alarms", "pod", "far", "csi"]]
    print(show.round(3).to_string(index=False))


def runs(dates):
    """Number of runs of consecutive calendar days among the given dates."""
    if len(dates) == 0:
        return 0
    d = pd.DatetimeIndex(sorted(dates))
    return int(1 + np.sum(np.diff(d.values).astype("timedelta64[D]").astype(int) > 1))


def joint(d):
    f = d / "episodes" / "daily_log_cqr_aci.parquet"
    if not f.exists():
        print("no daily joint probabilities yet:", f)
        return
    t = pd.read_parquet(f)
    out = {}
    for mode in ("pp", "nwp"):
        s = t[t["mode"] == mode].sort_values("issue").reset_index(drop=True)
        issue = pd.DatetimeIndex(s["issue"])
        for season, m in (("all", np.ones(len(s), bool)), ("winter", issue.month.isin(WINTER))):
            x = s[m].reset_index(drop=True)
            o = x["o_all3_250.0"].to_numpy(float)
            pi, pg = x["p_ind_all3_250.0"].to_numpy(), x["p_gauss_all3_250.0"].to_numpy()
            tg = pd.Series(pd.DatetimeIndex(x["issue"]))
            ev_dates = pd.DatetimeIndex(x["issue"])[o > 0]
            r = {"n": int(len(x)), "events": int(o.sum()), "episodes": runs(ev_dates), "freq": float(o.mean()),
                 "p_ind": float(pi.mean()), "p_gauss": float(pg.mean()),
                 "ratio_ind": float(pi.mean() / o.mean()), "ratio_gauss": float(pg.mean() / o.mean())}

            def ratio(fn_p):
                return lambda i: fn_p[i].mean() / o[i].mean() if o[i].sum() > 0 else np.nan
            for k, arr in (("ind", pi), ("gauss", pg)):
                lo, hi = month_ci(ratio(arr), tg)
                r[f"ratio_{k}_ci"] = [float(lo), float(hi)]
            bi, bg = (pi - o) ** 2, (pg - o) ** 2
            r["brier_change"] = float(bg.mean() / bi.mean() - 1)
            lo, hi = month_ci(lambda i: bg[i].mean() / bi[i].mean() - 1, tg)
            r["brier_change_ci"] = [float(lo), float(hi)]
            vi, vg = x["vs_ind"].to_numpy(), x["vs_gauss"].to_numpy()
            r["vs_change"] = float(vg.mean() / vi.mean() - 1)
            lo, hi = month_ci(lambda i: vg[i].mean() / vi[i].mean() - 1, tg)
            r["vs_change_ci"] = [float(lo), float(hi)]
            out[f"{mode}_{season}"] = r
    (d / "joint_episodes.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def vent_floor(vc, p, floor, min_hours=20):
    x = np.maximum(vc.to_numpy(dtype=float), floor)
    valid = np.isfinite(x).sum(axis=1)
    with np.errstate(all="ignore"):
        v = np.exp(np.nanmean(np.log(x), axis=1)) if abs(p) < 1e-6 else np.nanmean(x ** (-p), axis=1) ** (-1.0 / p)
    v[valid < min_hours] = np.nan
    return pd.Series(v, index=vc.index)


def ols(X, y, lag=7):
    """OLS with Newey-West (Bartlett) standard errors."""
    X = np.column_stack([np.ones(len(y)), X])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ b
    XtX_inv = np.linalg.inv(X.T @ X)
    S = (X * e[:, None]).T @ (X * e[:, None])
    for L in range(1, lag + 1):
        w = 1 - L / (lag + 1)
        G = (X[L:] * e[L:, None]).T @ (X[:-L] * e[:-L, None])
        S += w * (G + G.T)
    V = XtX_inv @ S @ XtX_inv
    r2 = 1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2)
    return b, np.sqrt(np.diag(V)), r2


def vent(d):
    out = {}
    city = load_city()["pm25"]
    mats = load_hourly_matrices()
    days = mats["vc10"].index
    win = days.month.isin(WINTER) & (days.year >= 2018) & (days.year <= 2023)
    sens = []
    for wind in ("vc10", "vc100"):
        for floor in (25.0, 100.0, 400.0):
            v = vent_floor(mats[wind], -0.1, floor)
            c = city.reindex(days)
            ok = win & np.isfinite(v.to_numpy()) & np.isfinite(c.to_numpy()) & (c.to_numpy() > 0)
            lx, ly = np.log(v.to_numpy()[ok]), np.log(c.to_numpy()[ok])
            slope, icpt = np.polyfit(lx, ly, 1)
            r2 = 1 - np.sum((ly - (slope * lx + icpt)) ** 2) / np.sum((ly - ly.mean()) ** 2)
            sens.append({"wind": wind, "floor": floor, "n": int(ok.sum()), "slope": float(slope), "r2": float(r2),
                         "share_hours_floored": float(np.nanmean(mats[wind].to_numpy()[win] < floor))})
    out["slope_sensitivity"] = sens
    print(pd.DataFrame(sens).round(3).to_string(index=False))
    # emulator error for daily log V at the selected exponents, days from 2 July 2024 with ERA5 boundary-layer height
    import lightgbm as lgb
    from blh_emulator import FEATS, PARAMS, add_features
    era = add_features(pd.read_parquet(INTERIM / "era5_delhi_hourly.parquet"))
    have = era["boundary_layer_height"].notna()
    era["y"] = np.log(era["boundary_layer_height"].clip(lower=10.0))
    fit_b = have & (era["time"] < "2024-01-01")
    m_b = lgb.LGBMRegressor(**PARAMS).fit(era.loc[fit_b, FEATS], era.loc[fit_b, "y"])
    chk = era.loc[have & (era["time"] >= "2024-07-02")].copy()
    chk["blh_hat"] = np.exp(m_b.predict(chk[FEATS]))
    theta = json.loads((d / "meta.json").read_text())["theta"]
    ps = {f"h{h}": float(theta[str(h)]["p"]) for h in (1, 2, 3)}
    ps.update({"p=-1": -1.0, "p=0": 1e-9, "p=1": 1.0})
    emu = []
    for name, p in ps.items():
        def dlv(col):
            vc = (chk["wind_speed_10m"] * chk[col])
            m = chk.assign(vc=vc).groupby("time")["vc"].mean()
            mat = pd.DataFrame({"date": m.index.floor("D"), "hour": m.index.hour, "vc": m.to_numpy()})
            mat = mat.pivot(index="date", columns="hour", values="vc")
            return np.log(vent_floor(mat, p, 100.0))
        lt, lh = dlv("boundary_layer_height"), dlv("blh_hat")
        for season, months in (("all", None), ("ONDJF", WINTER)):
            ok = lt.notna() & lh.notna()
            if months is not None:
                ok &= lt.index.month.isin(months)
            e = (lh[ok] - lt[ok]).to_numpy()
            yt = lt[ok].to_numpy()
            emu.append({"p": name, "season": season, "n": int(ok.sum()), "bias": float(e.mean()),
                        "sd": float(e.std(ddof=1)), "rmse": float(np.sqrt(np.mean(e ** 2))),
                        "r2": float(1 - np.sum(e ** 2) / np.sum((yt - yt.mean()) ** 2)),
                        "corr": float(np.corrcoef(yt, lh[ok].to_numpy())[0, 1])})
    out["emulator_daily_logV"] = emu
    print(pd.DataFrame(emu).round(3).to_string(index=False))
    # exploratory winter regression with persistence, previous-day ventilation, fires and month terms
    fires = pd.read_parquet(INTERIM / "firms_daily.parquet")
    fcol = "fires_ph" if "fires_ph" in fires.columns else fires.columns[0]
    v = vent_floor(mats["vc10"], -0.1, 100.0)
    df = pd.DataFrame({"lc": np.log(city.reindex(days)), "lv": np.log(v)}, index=days)
    df["lv1"] = df["lv"].shift(1)
    df["lc1"] = df["lc"].shift(1)
    df["fire"] = np.log1p(fires[fcol].reindex(days))
    sel = df[win].dropna()
    months = pd.get_dummies(sel.index.month, prefix="m", drop_first=True).to_numpy(float)
    X = np.column_stack([sel[["lv", "lv1", "lc1", "fire"]].to_numpy(), months])
    b, se, r2 = ols(X, sel["lc"].to_numpy())
    names = ["const", "log V", "log V previous day", "log C previous day", "log(1 + fires)"]
    out["winter_regression"] = {"n": int(len(sel)), "r2": float(r2), "hac_lag": 7,
                                "coef": {k: [float(b[i]), float(se[i])] for i, k in enumerate(names)}}
    lr = 1 - b[3]
    out["winter_regression"]["long_run_ventilation_elasticity"] = float((b[1] + b[2]) / lr)
    print(json.dumps(out["winter_regression"], indent=1))
    (d / "vent_checks.json").write_text(json.dumps(out, indent=1))


def main(d=None, parts="tradeoff,joint,vent"):
    d = Path(d) if d else RESULTS / "revision" / "hw"
    for part in parts.split(","):
        {"tradeoff": tradeoff, "joint": joint, "vent": vent}[part](d)


if __name__ == "__main__":
    main(*sys.argv[1:3])
