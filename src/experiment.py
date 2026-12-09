"""Dataset assembly and model fitting shared by the screening, tuning and test runs.

A forecast for target day D+h is made at the end of day D. Two families of learners share every feature:
  log model     z = log C_{D+h}
  VentBox model z = e_{D+h}, the ventilation-normalised emission index of common.py
With target='diff' the learner predicts z - z_ref, where z_ref is the same quantity on day D (carried
forward over at most three missing days), and the reference is added back afterwards.
"""
from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd

from common import INTERIM, base_features, emission_features, from_emission, hygro, ventilation

PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=15, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=4)
FOLDS = {2021: "2018-01-01", 2022: "2018-01-01", 2023: "2018-01-01"}


@dataclass(frozen=True)
class Theta:
    alpha: float = 0.5
    p: float = 0.25
    kappa: float = 0.0
    cb: float = 0.0


def load_fires(index: pd.DatetimeIndex) -> pd.DataFrame:
    """Daily FIRMS aggregates; days after the last released archive (2025-12-31) get the day-of-year median
    of 2017-2023, flagged in the column fires_imputed."""
    f = pd.read_parquet(INTERIM / "firms_daily.parquet")
    f.index = pd.to_datetime(f.index)
    hist = f.loc["2017-01-01":"2023-12-31"]
    clim = hist.groupby(hist.index.dayofyear).median()
    out = f.reindex(index)
    miss = out["fires_ph"].isna()
    for c in ["fires_ph", "frp_ph", "fires_near"]:
        out.loc[miss, c] = clim[c].reindex(index[miss].dayofyear).to_numpy()
    out["fires_imputed"] = miss.astype(int)
    return out


def fire_features(f: pd.DataFrame) -> pd.DataFrame:
    lf = np.log1p(f["fires_ph"])
    X = {f"logfires_l{k}": lf.shift(k) for k in range(3)}
    X["logfires_sum3"] = np.log1p(f["fires_ph"].rolling(3, min_periods=1).sum())
    X["logfires_sum7"] = np.log1p(f["fires_ph"].rolling(7, min_periods=1).sum())
    X["logfrp_l0"] = np.log1p(f["frp_ph"])
    X["logfires_near_l0"] = np.log1p(f["fires_near"])
    return pd.DataFrame(X, index=f.index)


def load_nwp_fut() -> dict:
    """Archived ECMWF IFS forecasts: lead -> (daily table, hourly matrices), indexed by valid date."""
    fut = {}
    for n in (1, 2, 3):
        d = pd.read_parquet(INTERIM / f"nwp_daily_lead{n}.parquet")
        d.index = pd.to_datetime(d.index)
        mats = {}
        for k in ("vc10", "vc100", "rh"):
            m = pd.read_parquet(INTERIM / f"nwp_mats_lead{n}_{k}.parquet")
            m.index = pd.to_datetime(m.index)
            m.columns = [int(c) for c in m.columns]
            mats[k] = m
        fut[n] = (d, mats)
    return fut


def target_met(city, mats, h, theta: Theta, fut=None):
    """Ventilation V and hygroscopic factor G of day D+h, indexed by issue day D (ERA5 or NWP lead h)."""
    if fut is None:
        V, G = ventilation(mats["vc10"], theta.p), hygro(mats["rh"], theta.kappa)
    else:
        m = {k: v.reindex(city.index) for k, v in fut[h][1].items()}
        V, G = ventilation(m["vc10"], theta.p), hygro(m["rh"], theta.kappa)
    return V.shift(-h), G.shift(-h)


def assemble(city, mats, h, theta: Theta | None, fires=None, fut=None):
    parts = [base_features(city, mats, h, fut=fut)]
    if fires is not None:
        parts.append(fire_features(fires))
    V = G = e = None
    if theta is not None:
        V = ventilation(mats["vc10"], theta.p)
        G = hygro(mats["rh"], theta.kappa)
        Xe, e = emission_features(city, G, V, theta.alpha, theta.cb)
        parts.append(Xe)
    return pd.concat(parts, axis=1), V, G, e


def fit_predict(Xtr, ztr, Xte, objective="quantile", tau=0.5, seeds=(0, 1, 2), params=None):
    preds = []
    for s in seeds:
        m = lgb.LGBMRegressor(objective=objective, alpha=tau, random_state=s, **(params or PARAMS))
        m.fit(Xtr, ztr)
        preds.append(m.predict(Xte))
    return np.mean(preds, axis=0)


def transformed_target(city, h, theta, e, target):
    """Return the learner target z (indexed by issue day D) and the reference added back afterwards."""
    if theta is None:
        level = np.log(city["pm25"])
    else:
        level = e
    z = level.shift(-h)
    ref = level.ffill(limit=3)
    if target == "diff":
        return z - ref, ref
    return z, pd.Series(0.0, index=city.index)


def back_transform(zhat, h, theta, V, G, sel):
    if theta is None:
        return np.exp(zhat)
    return from_emission(zhat, G.shift(-h)[sel].to_numpy(), V.shift(-h)[sel].to_numpy(), theta.alpha, theta.cb)


def forecast_quantiles(city, X, h, theta, V, G, e, tr, te, taus, target="diff", seeds=(0, 1, 2), params=None,
                       return_z=False):
    """Fit one LightGBM per quantile level in z space and return the back-transformed quantiles (n_te x K)."""
    z, ref = transformed_target(city, h, theta, e, target)
    ok = tr & z.notna().to_numpy()
    zq = np.column_stack([fit_predict(X[ok], z[ok], X[te], tau=t, seeds=seeds, params=params) for t in taus])
    zq = zq + ref[te].to_numpy()[:, None]
    zq = np.sort(zq, axis=1)
    q = np.column_stack([back_transform(zq[:, k], h, theta, V, G, te) for k in range(len(taus))])
    return (q, zq) if return_z else q
