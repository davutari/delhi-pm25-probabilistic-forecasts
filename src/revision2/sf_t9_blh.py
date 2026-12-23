"""How well the boundary-layer emulator reproduces ERA5 boundary-layer height (BLH) itself.

The emulator (src/blh_emulator.py) is a LightGBM regression of log BLH on hourly surface fields, fitted on ERA5 hours
before 2024; it gives BLH to the IFS forecasts, which carry none. Its fitted model is not stored (blh_emulator.py,
build_ifs_clean_leads.py and extra_checks.py refit it each time), so it is refitted here exactly as there (same data,
features, parameters and seed) except n_jobs = 2 (thread limit of this check). The refit is checked against two
stored outputs of the original fits: the emulated hours of data/interim/era5_delhi_hourly_filled.parquet (the ERA5
archive gap of 2024) and the daily log V errors of results/revision/hw/vent_checks.json (extra_checks.py).
Evaluation: hours with ERA5 BLH from 2 July 2024 (after the gap; the sample of blh_emulator.py and extra_checks.py),
four 0.25 degree cells; BLH in metres, emulated = exp(prediction); R^2 = 1 - SSE/SST, RMSE and bias (emulated minus
ERA5) in metres, also on log BLH; night = IST hours 18-05 (18:00 to 05:59), day = 06-17; October-February and all
months; per cell-hour and for the four-cell mean that enters the city ventilation.
Writes results/revision2/details/parts/t9_blh.json
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import sf_lib  # noqa: F401,E402

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from blh_emulator import FEATS, PARAMS, add_features  # noqa: E402
from extra_checks import vent_floor  # noqa: E402
from sf_lib import HW, P, WINTER, write_part  # noqa: E402

INTERIM = P / "data" / "interim"


def scores(t, e):
    t, e = np.asarray(t, float), np.asarray(e, float)
    lt, le = np.log(np.clip(t, 10, None)), np.log(np.clip(e, 10, None))
    return {"n": int(len(t)), "era5_mean_m": float(t.mean()), "era5_median_m": float(np.median(t)),
            "r2": float(1 - np.sum((e - t) ** 2) / np.sum((t - t.mean()) ** 2)),
            "rmse_m": float(np.sqrt(np.mean((e - t) ** 2))), "bias_m": float(np.mean(e - t)),
            "bias_pct_of_mean": float(100 * np.mean(e - t) / t.mean()),
            "r2_log": float(1 - np.sum((le - lt) ** 2) / np.sum((lt - lt.mean()) ** 2)),
            "rmse_log": float(np.sqrt(np.mean((le - lt) ** 2))), "bias_log": float(np.mean(le - lt))}


def main():
    era = add_features(pd.read_parquet(INTERIM / "era5_delhi_hourly.parquet"))
    have = era["boundary_layer_height"].notna()
    era["y"] = np.log(era["boundary_layer_height"].clip(lower=10.0))
    fit_b = have & (era["time"] < "2024-01-01")
    params = dict(PARAMS, n_jobs=2)
    m = lgb.LGBMRegressor(**params).fit(era.loc[fit_b, FEATS], era.loc[fit_b, "y"])
    out = {"label": "descriptive check of an existing component; refitted because no model is stored",
           "fit": {"hours": int(fit_b.sum()), "first": str(era.loc[fit_b, "time"].min()),
                   "last": str(era.loc[fit_b, "time"].max()), "params": params}}
    # check 1: the stored emulated hours of the 2024 archive gap
    filled = pd.read_parquet(INTERIM / "era5_delhi_hourly_filled.parquet",
                             columns=["time", "cell", "boundary_layer_height", "blh_emulated"])
    gap = filled[filled["blh_emulated"]].set_index(["time", "cell"])["boundary_layer_height"]
    eg = era.set_index(["time", "cell"]).loc[gap.index]
    pg = np.exp(m.predict(eg[FEATS]))
    out["check_gap_fill"] = {"hours": int(len(gap)),
                             "max_abs_log_diff": float(np.max(np.abs(np.log(pg) - np.log(gap.to_numpy())))),
                             "mean_abs_diff_m": float(np.mean(np.abs(pg - gap.to_numpy())))}
    # evaluation sample
    chk = era.loc[have & (era["time"] >= "2024-07-02")].copy()
    chk["blh_hat"] = np.exp(m.predict(chk[FEATS]))
    # check 2: daily log V at the exponent of lead 1, as extra_checks.vent
    theta = json.loads((HW / "meta.json").read_text())["theta"]
    stored = {(r["p"], r["season"]): r for r in json.loads((HW / "vent_checks.json").read_text())["emulator_daily_logV"]}
    chk2 = {}
    for name in ("h1", "h3"):
        p = float(theta[name[1]]["p"])

        def dlv(col):
            vc = chk["wind_speed_10m"] * chk[col]
            mm = chk.assign(vc=vc).groupby("time")["vc"].mean()
            mat = pd.DataFrame({"date": mm.index.floor("D"), "hour": mm.index.hour, "vc": mm.to_numpy()})
            return np.log(vent_floor(mat.pivot(index="date", columns="hour", values="vc"), p, 100.0))
        lt, lh = dlv("boundary_layer_height"), dlv("blh_hat")
        for season, months in (("all", None), ("ONDJF", WINTER)):
            ok = lt.notna() & lh.notna()
            if months is not None:
                ok &= lt.index.month.isin(months)
            e = (lh[ok] - lt[ok]).to_numpy()
            chk2[f"{name}_{season}"] = {"n": int(ok.sum()), "rmse": float(np.sqrt(np.mean(e ** 2))),
                                        "bias": float(e.mean()), "stored_rmse": stored[(name, season)]["rmse"],
                                        "stored_bias": stored[(name, season)]["bias"]}
    out["check_vent_checks"] = chk2
    # evaluation of BLH itself
    hr = chk["time"].dt.hour
    night = (hr >= 18) | (hr < 6)
    win = chk["time"].dt.month.isin(WINTER)
    city = chk.groupby("time")[["boundary_layer_height", "blh_hat"]].mean()
    chr_ = city.index.hour
    cn = (chr_ >= 18) | (chr_ < 6)
    cw = city.index.month.isin(WINTER)
    res = {"sample": {"first": str(chk["time"].min()), "last": str(chk["time"].max()),
                      "cell_hours": int(len(chk)), "city_hours": int(len(city))}}
    for sname, s_cell, s_city in (("oct_feb", win, cw), ("all_months", np.ones(len(chk), bool), np.ones(len(city), bool))):
        for pname, p_cell, p_city in (("night_18_06", night, cn), ("day_06_18", ~night, ~cn),
                                       ("all_hours", np.ones(len(chk), bool), np.ones(len(city), bool))):
            sc = np.asarray(s_cell & p_cell)
            sy = np.asarray(s_city & p_city)
            res[f"{sname}|{pname}"] = {
                "cell_hour": scores(chk.loc[sc, "boundary_layer_height"], chk.loc[sc, "blh_hat"]),
                "four_cell_mean": scores(city.loc[sy, "boundary_layer_height"], city.loc[sy, "blh_hat"])}
            r = res[f"{sname}|{pname}"]["four_cell_mean"]
            print(f"{sname:10s} {pname:12s} n {r['n']:6d} ERA5 mean {r['era5_mean_m']:7.1f} m  R2 {r['r2']:.3f}  "
                  f"RMSE {r['rmse_m']:6.1f} m  bias {r['bias_m']:+6.1f} m ({r['bias_pct_of_mean']:+.1f} %)  "
                  f"R2 log {r['r2_log']:.3f}", flush=True)
    # by night hour in October-February (four-cell mean), to show where the error sits
    byh = {}
    for H in list(range(18, 24)) + list(range(0, 6)):
        sy = np.asarray(cw & (chr_ == H))
        byh[str(H)] = scores(city.loc[sy, "boundary_layer_height"], city.loc[sy, "blh_hat"])
    res["oct_feb_by_night_hour_four_cell_mean"] = byh
    out["evaluation"] = res
    print("gap-fill check", out["check_gap_fill"], flush=True)
    print("vent_checks check", chk2, flush=True)
    write_part("t9_blh", out, "sf_t9_blh.py")


if __name__ == "__main__":
    main()
