"""Run times of one operational year on an otherwise idle machine, for the text.

For each lead time h the VentBox-CQR learner (tuned theta) and the LightGBM-log learner are trained once on all
target days 2018-01-01 .. 2025-12-31, as in the main run for the year 2026. Timed separately: feature assembly for
the whole record, training of the 19 quantile levels with two seeds (38 models), the forecast of one day from the
fitted models, and one update of the conformal offsets. The main-run timings in meta.json were taken while several
jobs shared the CPU, so they overstate the cost; this script gives the clean figures. Run it only when no other
job is running.

Usage: python -I src/time_one_year.py [n_jobs]
"""
import json
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402

from common import RESULTS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from exp_main import SEEDS, TAUS, load_thetas  # noqa: E402
from experiment import PARAMS, Theta, assemble, load_fires, transformed_target  # noqa: E402


def main(n_jobs="2"):
    params = dict(PARAMS, n_jobs=int(n_jobs))
    t0 = time.perf_counter()
    city, mats = load_city(), load_hourly_matrices()
    fires = load_fires(city.index)
    out = {"processor": platform.processor(), "logical_cpus": os.cpu_count(), "python": platform.python_version(),
           "lightgbm": lgb.__version__, "n_jobs": int(n_jobs), "load_s": round(time.perf_counter() - t0, 2), "h": {}}
    thetas = load_thetas("level", True, "")
    idx = city.index
    for h in (1, 2, 3):
        rec = {}
        y = city["pm25"].shift(-h)
        tr = target_mask(idx, h, "2018-01-01", "2025-12-31") & y.notna().to_numpy()
        te = target_mask(idx, h, "2026-01-01", "2026-12-31") & y.notna().to_numpy()
        for name, theta in (("log", None), ("vbox", Theta(**thetas[h]))):
            t1 = time.perf_counter()
            X, _, _, e = assemble(city, mats, h, theta, fires)
            z, _ = transformed_target(city, h, theta, e if theta is not None else None, "level")
            t_feat = time.perf_counter() - t1
            ok = tr & z.notna().to_numpy()
            t2 = time.perf_counter()
            models = [lgb.LGBMRegressor(objective="quantile", alpha=float(t), random_state=s, **params)
                      .fit(X[ok], z[ok]) for t in TAUS for s in SEEDS]
            t_fit = time.perf_counter() - t2
            day = X[te].iloc[[-1]]
            t3 = time.perf_counter()
            for _ in range(20):
                [m.predict(day) for m in models]
            t_day = (time.perf_counter() - t3) / 20
            rec[name] = {"n_train": int(ok.sum()), "n_features": int(X.shape[1]), "n_models": len(models),
                         "features_s": round(t_feat, 2), "fit_s": round(t_fit, 2), "forecast_one_day_s": round(t_day, 4)}
        out["h"][str(h)] = rec
        print(h, json.dumps(rec), flush=True)
    # one update of the 19 conformal offsets, equation (aci)
    rng = np.random.default_rng(0)
    d, s = np.zeros(len(TAUS)), rng.normal(size=len(TAUS))
    t4 = time.perf_counter()
    for _ in range(10000):
        d += 0.02 * ((s > d).astype(float) - (1 - TAUS))
    out["aci_update_us"] = round((time.perf_counter() - t4) / 10000 * 1e6, 2)
    (RESULTS / "timing_one_year.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:])
