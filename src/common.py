"""Shared data access, ventilation physics, features and metrics for the Delhi PM2.5 experiments.

Conventions
- Days are IST calendar days. A forecast is issued at the end of day D and targets the daily mean of D+h.
- City PM2.5 is the mean of station-day means (>= 18 valid hours per station, >= 10 stations).
- Hourly ventilation VC_h = U10_h * BLH_h, averaged over the four ERA5 cells that cover Delhi.
- Box-model transform (FZ049, FZ050):
      C_d = G_d(kappa) * [ C_b + exp(e_d) * V_d(p)^(-alpha) ]
      V_d(p) = ( mean_h max(VC_h, VC_FLOOR)^(-p) )^(-1/p)        power-mean ventilation, p=1 harmonic, p->0 geometric
      G_d(kappa) = mean_h [ 1 + kappa * RH_h / (100 - RH_h) ]     hygroscopic growth, RH capped at 95 %
  e_d is the ventilation-normalised emission index that the learner forecasts.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data" / "interim"
RESULTS = ROOT / "results"

DIWALI = {2016: "2016-10-30", 2017: "2017-10-19", 2018: "2018-11-07", 2019: "2019-10-27", 2020: "2020-11-14",
          2021: "2021-11-04", 2022: "2022-10-24", 2023: "2023-11-12", 2024: "2024-10-31", 2025: "2025-10-20",
          2026: "2026-11-08"}
THRESHOLDS = (120.0, 250.0)
VC_FLOOR = 100.0
EPS = 1.0
POLL_OBS = ["pm10", "no2", "co", "o3", "so2", "nh3", "no"]
MET_OBS = ["at", "rh", "ws", "sr", "bp"]
START, END = "2017-01-01", "2026-09-30"


def load_city() -> pd.DataFrame:
    c = pd.read_parquet(INTERIM / "daily_city.parquet")
    c.index = pd.to_datetime(c.index)
    return c.reindex(pd.date_range(START, END, freq="D"))


def load_hourly_matrices(path: Path | None = None) -> dict[str, pd.DataFrame]:
    """Date x 24 matrices (IST hours) of cell-mean hourly VC with 10 m and 100 m wind, and RH."""
    filled = INTERIM / "era5_delhi_hourly_filled.parquet"
    e = pd.read_parquet(path or (filled if filled.exists() else INTERIM / "era5_delhi_hourly.parquet"))
    return matrices_from_hourly(e)


def matrices_from_hourly(e: pd.DataFrame) -> dict[str, pd.DataFrame]:
    e = e.copy()
    e["vc10"] = e["wind_speed_10m"] * e["boundary_layer_height"]
    e["vc100"] = e["wind_speed_100m"] * e["boundary_layer_height"]
    h = e.groupby("time")[["vc10", "vc100", "relative_humidity_2m"]].mean()
    h["date"] = h.index.floor("D")
    h["hour"] = h.index.hour
    days = pd.date_range(START, END, freq="D")
    out = {}
    for col, name in [("vc10", "vc10"), ("vc100", "vc100"), ("relative_humidity_2m", "rh")]:
        out[name] = h.pivot(index="date", columns="hour", values=col).reindex(days)
    return out


def ventilation(vc: pd.DataFrame, p: float, min_hours: int = 20) -> pd.Series:
    x = np.maximum(vc.to_numpy(dtype=float), VC_FLOOR)
    valid = np.isfinite(x).sum(axis=1)
    with np.errstate(all="ignore"):
        if abs(p) < 1e-6:
            v = np.exp(np.nanmean(np.log(x), axis=1))
        else:
            v = np.nanmean(x ** (-p), axis=1) ** (-1.0 / p)
    v[valid < min_hours] = np.nan
    return pd.Series(v, index=vc.index)


def hygro(rh: pd.DataFrame, kappa: float, min_hours: int = 20) -> pd.Series:
    r = np.clip(rh.to_numpy(dtype=float), 0.0, 95.0)
    valid = np.isfinite(r).sum(axis=1)
    with np.errstate(all="ignore"):
        g = np.nanmean(1.0 + kappa * r / (100.0 - r), axis=1)
    g[valid < min_hours] = np.nan
    return pd.Series(g, index=rh.index)


def to_emission(c, G, V, alpha, cb):
    return np.log(np.maximum(c / G - cb, EPS)) + alpha * np.log(V)


def from_emission(e, G, V, alpha, cb):
    return G * (cb + np.exp(e) * V ** (-alpha))


def diwali_distance(dates: pd.DatetimeIndex) -> np.ndarray:
    anchors = np.array([pd.Timestamp(v).value for v in DIWALI.values()])
    t = dates.asi8[:, None]
    k = (t - anchors[None, :]) / 86400e9
    best = k[np.arange(len(dates)), np.abs(k).argmin(axis=1)]
    return np.clip(best, -30, 30)


def base_features(city: pd.DataFrame, mats: dict, h: int, fut: dict | None = None) -> pd.DataFrame:
    """Features known at the end of day D for target day D+h.

    Meteorology of the days D+1..D+h comes from `fut`, a dict lead -> (daily table, hourly matrices) indexed by
    valid date (archived NWP forecasts at that lead). Without `fut`, ERA5 stands in for the forecast
    (perfect prognosis). Days up to D always use ERA5, which stands in for the operational analysis.
    """
    idx = city.index
    pm = city["pm25"]
    era_cols = [c for c in city.columns if c.startswith("era_")]

    def fut_daily(col, j):
        if fut is None:
            return city[col].shift(-j)
        return fut[j][0][col].reindex(idx).shift(-j)

    def fut_mats(j):
        return mats if fut is None else {k: v.reindex(idx) for k, v in fut[j][1].items()}

    X = {f"pm25_l{k}": pm.shift(k) for k in range(7)}
    X["pm25_last6h_l0"] = city["pm25_last6h"]
    X["pm25_ma3"] = pm.rolling(3, min_periods=2).mean()
    X["pm25_ma7"] = pm.rolling(7, min_periods=4).mean()
    X["pm25_std_l0"] = city["pm25_std"]
    X["pm25_max_l0"] = city["pm25_max"]
    for v in POLL_OBS + MET_OBS:
        X[f"{v}_l0"] = city[v]
    for c in era_cols:
        X[f"{c}_l0"] = city[c]
        X[f"f_{c}"] = fut_daily(c, h)
    for p, tag in [(-1.0, "ar"), (0.0, "ge"), (1.0, "ha")]:
        X[f"logV{tag}_l0"] = np.log(ventilation(mats["vc10"], p))
        lvj = {j: np.log(ventilation(fut_mats(j)["vc10"], p)).shift(-j) for j in range(1, h + 1)}
        X[f"f_logV{tag}"] = lvj[h]
        if h > 1:
            X[f"f_logV{tag}_path"] = sum(lvj.values()) / h
    X["rhg_l0"] = hygro(mats["rh"], 1.0) - 1.0
    X["f_rhg"] = (hygro(fut_mats(h)["rh"], 1.0) - 1.0).shift(-h)
    if h > 1:
        X["f_precip_path"] = sum(fut_daily("era_precip", j) for j in range(1, h + 1))
    t = idx + pd.Timedelta(days=h)
    doy = t.dayofyear.to_numpy()
    X["f_doy_sin"] = pd.Series(np.sin(2 * np.pi * doy / 365.25), index=idx)
    X["f_doy_cos"] = pd.Series(np.cos(2 * np.pi * doy / 365.25), index=idx)
    X["f_dow"] = pd.Series(t.dayofweek.to_numpy(), index=idx)
    X["f_diwali"] = pd.Series(diwali_distance(t), index=idx)
    return pd.DataFrame(X, index=idx)


def emission_features(city: pd.DataFrame, G: pd.Series, V: pd.Series, alpha: float, cb: float):
    e = to_emission(city["pm25"], G, V, alpha, cb)
    X = {f"e_l{k}": e.shift(k) for k in range(7)}
    X["e_ma7"] = e.rolling(7, min_periods=4).mean()
    X["e_last6h_l0"] = to_emission(city["pm25_last6h"], G, V, alpha, cb)
    return pd.DataFrame(X, index=city.index), e


def target_mask(idx: pd.DatetimeIndex, h: int, start: str, end: str) -> np.ndarray:
    t = idx + pd.Timedelta(days=h)
    return np.asarray((t >= pd.Timestamp(start)) & (t <= pd.Timestamp(end)))


def event_metrics(y, yhat, c):
    obs, fc = y > c, yhat > c
    H = int(np.sum(obs & fc)); M = int(np.sum(obs & ~fc)); F = int(np.sum(~obs & fc)); N = int(np.sum(~obs & ~fc))
    pod = H / (H + M) if H + M else np.nan
    far = F / (H + F) if H + F else np.nan
    csi = H / (H + M + F) if H + M + F else np.nan
    den = (H + M) * (M + N) + (H + F) * (F + N)
    hss = 2.0 * (H * N - M * F) / den if den else np.nan
    acc = (H + N) / (H + M + F + N) if H + M + F + N else np.nan
    return {"n_obs_events": H + M, "hits": H, "misses": M, "false_alarms": F, "pod": pod, "far": far, "csi": csi,
            "hss": hss, "acc": acc}


def point_metrics(y, yhat, ypers) -> dict:
    y, yhat, ypers = (np.asarray(a, dtype=float) for a in (y, yhat, ypers))
    err = yhat - y
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    out = {"n": len(y), "mae": mae, "rmse": rmse, "bias": float(np.mean(err)),
           "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
           "ss_mae": 1 - mae / float(np.mean(np.abs(ypers - y))),
           "ss_rmse": 1 - rmse / float(np.sqrt(np.mean((ypers - y) ** 2)))}
    for c in THRESHOLDS:
        for k, v in event_metrics(y, yhat, c).items():
            out[f"{k}_{int(c)}"] = v
    return out
