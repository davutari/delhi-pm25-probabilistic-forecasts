"""CMA-ES selection of the VentBox physical parameters theta_h = (alpha, p, kappa, C_b) for one horizon h.

Objective: a three-quantile approximation of the CRPS, mean over tau in {0.1, 0.5, 0.9} of 2 x pinball loss,
pooled over the rolling-origin validation years 2021-2023 (training from 2018 to the year before). To keep the
search affordable on a laptop CPU, the learner inside the search is a cheaper surrogate of the final one
(300 trees at learning rate 0.06, one seed); each objective call fits 3 folds x 3 quantiles models and the
candidates of one generation run in parallel processes. Only data before 2024 are used.

Usage: python -I src/exp_tune.py <h> <target: level|diff> <fire: 0|1> [popsize] [generations]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import cma  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import RESULTS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from experiment import FOLDS, PARAMS, Theta, assemble, forecast_quantiles, load_fires  # noqa: E402

LOWER = np.array([0.0, -0.5, 0.0, 0.0])
UPPER = np.array([1.5, 1.5, 0.6, 40.0])
SEEDS = (0,)
SEARCH_PARAMS = dict(PARAMS, n_estimators=300, learning_rate=0.06, n_jobs=2)
_CACHE = {}


def _data():
    if not _CACHE:
        city = load_city()
        _CACHE.update(city=city, mats=load_hourly_matrices(), fires=load_fires(city.index))
    return _CACHE


def to_theta(x):
    v = LOWER + (UPPER - LOWER) * np.clip(x, 0, 1)
    return Theta(alpha=float(v[0]), p=float(v[1]), kappa=float(v[2]), cb=float(v[3]))


QTAUS = (0.1, 0.5, 0.9)


def objective(args):
    x, h, target, use_fire = args
    d = _data()
    city, mats = d["city"], d["mats"]
    fires = d["fires"] if use_fire else None
    theta = None if x is None else to_theta(np.asarray(x))
    idx = city.index
    loss, n = 0.0, 0
    params = SEARCH_PARAMS
    y = city["pm25"].shift(-h)
    X, V, G, e = assemble(city, mats, h, theta, fires)
    for year, start in FOLDS.items():
        tr = target_mask(idx, h, start, f"{year - 1}-12-31") & y.notna().to_numpy()
        te = target_mask(idx, h, f"{year}-01-01", f"{year}-12-31") & y.notna().to_numpy()
        q = forecast_quantiles(city, X, h, theta, V, G, e, tr, te, list(QTAUS), target=target, seeds=SEEDS,
                               params=params)
        yt = y[te].to_numpy()
        ok = np.isfinite(q).all(axis=1)
        u = yt[ok, None] - q[ok]
        t = np.array(QTAUS)[None, :]
        loss += float(np.sum(2 * np.maximum(t * u, (t - 1) * u)) / len(QTAUS))
        n += int(ok.sum())
    return loss / n


def main(h="1", target="level", use_fire="1", popsize=8, generations=10):
    h, use_fire = int(h), bool(int(use_fire))
    popsize, generations = int(popsize), int(generations)
    out = RESULTS / "tune"
    out.mkdir(parents=True, exist_ok=True)
    tag = f"h{h}_{target}_fire{int(use_fire)}"
    x0 = (np.array([0.5, 0.25, 0.05, 5.0]) - LOWER) / (UPPER - LOWER)
    es = cma.CMAEvolutionStrategy(x0, 0.2, {"bounds": [0, 1], "popsize": popsize, "seed": 1, "verbose": -9})
    hist, t0 = [], time.time()
    with ProcessPoolExecutor(max_workers=4) as pool:
        ref_log, ref_theta0 = pool.map(objective, [(None, h, target, use_fire), (x0, h, target, use_fire)])
        print(f"h={h} reference log learner {ref_log:.4f}, theta0 {ref_theta0:.4f}", flush=True)
        for g in range(generations):
            xs = es.ask()
            fs = list(pool.map(objective, [(x, h, target, use_fire) for x in xs]))
            es.tell(xs, fs)
            for x, f in zip(xs, fs):
                hist.append({"gen": g, "qs": f, **to_theta(x).__dict__})
            best = to_theta(es.result.xbest)
            print(f"h={h} gen {g} best {es.result.fbest:.4f} theta {best} sigma {es.sigma:.3f} "
                  f"{time.time() - t0:.0f} s", flush=True)
            pd.DataFrame(hist).to_csv(out / f"cmaes_{tag}.csv", index=False)
    best = to_theta(es.result.xbest)
    (out / f"best_theta_{tag}.json").write_text(json.dumps(
        {"h": h, "theta": best.__dict__, "qs": es.result.fbest, "qs_log_learner": ref_log, "qs_theta0": ref_theta0,
         "evaluations": len(hist),
         "seconds": round(time.time() - t0), "objective": "mean 2*pinball over tau 0.1, 0.5, 0.9, folds 2021-2023"},
        indent=2))
    print("best", best, es.result.fbest)


if __name__ == "__main__":
    main(*sys.argv[1:])
