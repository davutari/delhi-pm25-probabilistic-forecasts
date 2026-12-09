"""Day-1 screening: does the ventilation-box target transform help a LightGBM forecaster?

Training targets 2018-2022, validation targets 2023, horizons 1-3 days, perfect-prognosis ERA5 for D+h.
Variants
  persistence, climatology            reference forecasts
  lgb_raw_l2, lgb_raw_q50              LightGBM on PM2.5 (squared error, median)
  lgb_log_q50                          LightGBM median on log PM2.5 (= box transform with alpha=kappa=C_b=0)
  lgb_log_q50_elag                     as above plus emission-index lag features (alpha=1, p=0.5)
  vbox_a{alpha}_p{p}                   median of the emission index e_{D+h}, back-transformed with V and G of D+h
Usage: python -I src/exp_day1.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import (RESULTS, base_features, emission_features, from_emission, hygro, load_city,  # noqa: E402
                    load_hourly_matrices, point_metrics, target_mask, ventilation)

PARAMS = dict(n_estimators=600, learning_rate=0.03, num_leaves=15, min_child_samples=15, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0, verbose=-1, n_jobs=4)
SEEDS = (0, 1, 2)
ALPHAS = (0.5, 0.75, 1.0, 1.25)
POWERS = (-1.0, 0.0, 0.5, 1.0)


def fit_predict(Xtr, ytr, Xte, objective="quantile", alpha=0.5):
    preds = []
    for s in SEEDS:
        m = lgb.LGBMRegressor(objective=objective, alpha=alpha, random_state=s, **PARAMS)
        m.fit(Xtr, ytr)
        preds.append(m.predict(Xte))
    return np.mean(preds, axis=0)


def main():
    out_dir = RESULTS / "day1"
    out_dir.mkdir(parents=True, exist_ok=True)
    city = load_city()
    mats = load_hourly_matrices()
    idx = city.index
    rows, t0 = [], time.time()
    for h in (1, 2, 3):
        Xb = base_features(city, mats, h)
        y = city["pm25"].shift(-h)
        tr = target_mask(idx, h, "2018-01-01", "2022-12-31") & y.notna().to_numpy()
        va = target_mask(idx, h, "2023-01-01", "2023-12-31") & y.notna().to_numpy()
        yv = y[va].to_numpy()
        pers = city["pm25"][va].to_numpy()
        ok_pers = np.isfinite(pers)
        tdoy = (idx + pd.Timedelta(days=h)).dayofyear
        clim_tab = pd.Series(y[tr].to_numpy(), index=tdoy[tr]).groupby(level=0).mean()
        clim_tab = clim_tab.reindex(range(1, 367)).interpolate(limit_direction="both")
        clim_s = pd.concat([clim_tab.iloc[-15:], clim_tab, clim_tab.iloc[:15]]).rolling(15, center=True).mean()
        clim_tab = clim_s.iloc[15:-15]
        preds = {"persistence": pers, "climatology": clim_tab.loc[tdoy[va]].to_numpy()}
        preds["lgb_raw_l2"] = fit_predict(Xb[tr], y[tr], Xb[va], objective="regression")
        preds["lgb_raw_q50"] = fit_predict(Xb[tr], y[tr], Xb[va])
        preds["lgb_log_q50"] = np.exp(fit_predict(Xb[tr], np.log(y[tr]), Xb[va]))
        G = hygro(mats["rh"], 0.0)
        for a in ALPHAS:
            for p in POWERS:
                V = ventilation(mats["vc10"], p)
                Xe, e = emission_features(city, G, V, a, 0.0)
                X = pd.concat([Xb, Xe], axis=1)
                if a == 1.0 and p == 0.5:
                    preds["lgb_log_q50_elag"] = np.exp(fit_predict(X[tr], np.log(y[tr]), X[va]))
                et = e.shift(-h)
                ok = tr & et.notna().to_numpy()
                pe = fit_predict(X[ok], et[ok], X[va])
                preds[f"vbox_a{a}_p{p}"] = from_emission(pe, G.shift(-h)[va].to_numpy(), V.shift(-h)[va].to_numpy(),
                                                         a, 0.0)
        for name, ph in preds.items():
            m = ok_pers & np.isfinite(ph)
            r = point_metrics(yv[m], ph[m], pers[m])
            r.update({"h": h, "model": name})
            rows.append(r)
        pd.DataFrame({"date_target": (idx + pd.Timedelta(days=h))[va], "y": yv, **preds}).to_parquet(
            out_dir / f"preds_h{h}.parquet", index=False)
        print(f"h={h} done, {Xb.shape[1]} base features, train {tr.sum()}, val {va.sum()}, "
              f"{time.time() - t0:.0f} s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "metrics_val2023.csv", index=False)
    cols = ["h", "model", "mae", "rmse", "r2", "bias", "ss_mae", "csi_120", "csi_250", "pod_250", "far_250",
            "n_obs_events_250"]
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.precision", 3):
        for h in (1, 2, 3):
            print(res[res.h == h][cols].sort_values("mae").to_string(index=False))


if __name__ == "__main__":
    main()
