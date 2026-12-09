"""Emulate ERA5 boundary-layer height (BLH) from surface fields.

Two uses
1. fill the archive gap of ERA5 BLH over Delhi (2024-01-01 05:00 .. 2024-07-01 04:00 IST);
2. derive BLH from archived ECMWF IFS forecasts, which do not include BLH.
The emulator is a LightGBM regression of log BLH on hourly surface fields, their within-day context and the
calendar. It is fitted on ERA5 hours before 2024 only, so no test-period information enters it.

Usage: python -I blh_emulator.py <interim_dir> <results_dir>
"""
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

SURF = ["temperature_2m", "dew_point_2m", "relative_humidity_2m", "wind_speed_10m", "wind_speed_100m",
        "shortwave_radiation", "cloud_cover", "surface_pressure", "precipitation"]
FEATS = SURF + ["hsin", "hcos", "dsin", "dcos", "wdsin", "wdcos", "shear", "ratio", "dT1", "dT3", "t_rel", "dtr",
                "sw_cum", "ws_dmean", "cloud_dmean", "dpd", "cell_id"]
CELLS = {"sw": 0, "se": 1, "nw": 2, "ne": 3}
PARAMS = dict(n_estimators=900, learning_rate=0.05, num_leaves=63, min_child_samples=50, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=6, random_state=0)


def add_features(e: pd.DataFrame, series_keys=("cell",)) -> pd.DataFrame:
    e = e.sort_values(list(series_keys) + ["time"]).copy()
    hour = e["time"].dt.hour
    doy = e["time"].dt.dayofyear
    e["date"] = e["time"].dt.floor("D")
    e["hsin"], e["hcos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)
    e["dsin"], e["dcos"] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
    wd = np.deg2rad(e["wind_direction_10m"])
    e["wdsin"], e["wdcos"] = np.sin(wd), np.cos(wd)
    e["shear"] = e["wind_speed_100m"] - e["wind_speed_10m"]
    e["ratio"] = e["wind_speed_100m"] / e["wind_speed_10m"].clip(lower=0.1)
    g = e.groupby(list(series_keys), sort=False)["temperature_2m"]
    e["dT1"] = g.diff(1)
    e["dT3"] = g.diff(3)
    gd = e.groupby(list(series_keys) + ["date"], sort=False)
    tmin = gd["temperature_2m"].transform("min")
    e["t_rel"] = e["temperature_2m"] - tmin
    e["dtr"] = gd["temperature_2m"].transform("max") - tmin
    e["sw_cum"] = gd["shortwave_radiation"].cumsum()
    e["ws_dmean"] = gd["wind_speed_10m"].transform("mean")
    e["cloud_dmean"] = gd["cloud_cover"].transform("mean")
    e["dpd"] = e["temperature_2m"] - e["dew_point_2m"]
    e["cell_id"] = e["cell"].map(CELLS)
    return e


def daily_logv(e: pd.DataFrame, blh_col: str, p: float = 0.5) -> pd.Series:
    vc = (e["wind_speed_10m"] * e[blh_col]).clip(lower=100.0)
    t = e.assign(vc=vc).groupby("time")["vc"].mean()
    d = t.groupby(t.index.floor("D")).apply(lambda x: np.mean(x.to_numpy() ** (-p)) ** (-1 / p) if len(x) == 24
                                             else np.nan)
    return np.log(d)


def scores(y, yhat):
    return {"r2": float(1 - np.sum((yhat - y) ** 2) / np.sum((y - y.mean()) ** 2)),
            "rmse": float(np.sqrt(np.mean((yhat - y) ** 2))), "bias": float(np.mean(yhat - y)), "n": int(len(y))}


def main(interim: Path, results: Path):
    era = pd.read_parquet(interim / "era5_delhi_hourly.parquet")
    era = add_features(era)
    have = era["boundary_layer_height"].notna()
    era["y"] = np.log(era["boundary_layer_height"].clip(lower=10.0))
    fit_a = have & (era["time"] < "2023-01-01")
    m_a = lgb.LGBMRegressor(**PARAMS).fit(era.loc[fit_a, FEATS], era.loc[fit_a, "y"])
    report = {}
    for name, sel in [("val_2023", have & era["time"].between("2023-01-01", "2023-12-31 23:00")),
                      ("check_2024h2_2026", have & (era["time"] >= "2024-07-02"))]:
        pred = m_a.predict(era.loc[sel, FEATS])
        report[f"hourly_logblh_{name}"] = scores(era.loc[sel, "y"].to_numpy(), pred)
        sub = era.loc[sel].copy()
        sub["blh_hat"] = np.exp(pred)
        lv_true, lv_hat = daily_logv(sub, "boundary_layer_height"), daily_logv(sub, "blh_hat")
        ok = lv_true.notna() & lv_hat.notna()
        report[f"daily_logV_p0.5_{name}"] = scores(lv_true[ok].to_numpy(), lv_hat[ok].to_numpy())
    # final emulator: all ERA5 hours before 2024
    fit_b = have & (era["time"] < "2024-01-01")
    m_b = lgb.LGBMRegressor(**PARAMS).fit(era.loc[fit_b, FEATS], era.loc[fit_b, "y"])
    gap = ~have & era[SURF].notna().all(axis=1)
    era["blh_emulated"] = gap
    era.loc[gap, "boundary_layer_height"] = np.exp(m_b.predict(era.loc[gap, FEATS]))
    keep = [c for c in pd.read_parquet(interim / "era5_delhi_hourly.parquet").columns] + ["blh_emulated"]
    era[keep].to_parquet(interim / "era5_delhi_hourly_filled.parquet", index=False)
    report["filled_hours"] = int(gap.sum())
    nwp_path = interim / "nwp_ecmwf_ifs025_leads_hourly.parquet"
    if nwp_path.exists():
        nwp = add_features(pd.read_parquet(nwp_path), series_keys=("cell", "lead_day"))
        okn = nwp[FEATS[:-1]].notna().all(axis=1)
        nwp["boundary_layer_height"] = np.nan
        nwp.loc[okn, "boundary_layer_height"] = np.exp(m_b.predict(nwp.loc[okn, FEATS]))
        cols = ["time", "cell", "lead_day"] + SURF + ["wind_direction_10m", "boundary_layer_height"]
        nwp[cols].to_parquet(interim / "nwp_ecmwf_ifs025_leads_hourly_blh.parquet", index=False)
        report["nwp_hours_with_blh"] = int(okn.sum())
    imp = pd.Series(m_b.booster_.feature_importance("gain"), index=FEATS).sort_values(ascending=False)
    report["top_features_gain"] = {k: round(float(v) / imp.sum(), 3) for k, v in imp.head(8).items()}
    results.mkdir(parents=True, exist_ok=True)
    (results / "blh_emulator.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
