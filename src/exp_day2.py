"""Day-2 screening on three rolling-origin folds (validation years 2021, 2022, 2023; training from 2018).

Factors: learner target (log PM2.5 vs VentBox emission index), level vs difference target, fire features.
Median forecasts only. Pooled metrics over the three validation years.
Usage: python -I src/exp_day2.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS, load_city, load_hourly_matrices, point_metrics, target_mask  # noqa: E402
from experiment import FOLDS, Theta, assemble, forecast_quantiles, load_fires  # noqa: E402

THETA0 = Theta(alpha=0.5, p=0.25, kappa=0.0, cb=0.0)


def main():
    out_dir = RESULTS / "day2"
    out_dir.mkdir(parents=True, exist_ok=True)
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index)
    idx = city.index
    rows, t0 = [], time.time()
    variants = [(fam, tgt, fire) for fam in ("log", "vbox") for tgt in ("level", "diff") for fire in (False, True)]
    for h in (1, 2, 3):
        y = city["pm25"].shift(-h)
        store = {}
        for fam, tgt, fire in variants:
            theta = THETA0 if fam == "vbox" else None
            X, V, G, e = assemble(city, mats, h, theta, fires if fire else None)
            preds = []
            for year, start in FOLDS.items():
                tr = target_mask(idx, h, start, f"{year - 1}-12-31") & y.notna().to_numpy()
                te = target_mask(idx, h, f"{year}-01-01", f"{year}-12-31") & y.notna().to_numpy()
                q = forecast_quantiles(city, X, h, theta, V, G, e, tr, te, [0.5], target=tgt)
                preds.append(pd.Series(q[:, 0], index=idx[te]))
            store[f"{fam}_{tgt}_{'fire' if fire else 'nofire'}"] = pd.concat(preds)
        sel = pd.concat(list(store.values()), axis=1).index
        yv = y.reindex(sel).to_numpy()
        pers = city["pm25"].reindex(sel).to_numpy()
        m = np.isfinite(pers) & np.isfinite(yv)
        for name, s in store.items():
            ph = s.reindex(sel).to_numpy()
            mm = m & np.isfinite(ph)
            r = point_metrics(yv[mm], ph[mm], pers[mm])
            r.update({"h": h, "model": name})
            rows.append(r)
        pd.DataFrame({"y": yv, "persistence": pers, **{k: v.reindex(sel).to_numpy() for k, v in store.items()}},
                     index=sel).to_parquet(out_dir / f"preds_h{h}.parquet")
        print(f"h={h} done {time.time() - t0:.0f} s", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out_dir / "metrics_folds2021_2023.csv", index=False)
    cols = ["h", "model", "mae", "rmse", "r2", "bias", "ss_mae", "csi_120", "csi_250", "pod_250", "far_250",
            "hss_250", "n_obs_events_250"]
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.precision", 3):
        for h in (1, 2, 3):
            print(res[res.h == h][cols].sort_values("mae").to_string(index=False))


if __name__ == "__main__":
    main()
