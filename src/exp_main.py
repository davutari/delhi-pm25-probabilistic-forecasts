"""Main rolling-origin run.

For every evaluation year Y in 2020..2026 and horizon h in 1..3, the learners are trained on target days
2018-01-01 .. (Y-1)-12-31 and predict the target days of year Y (2026: to 2026-09-30).
Learners (identical features and LightGBM settings unless stated)
  log    quantile LightGBM on log PM2.5
  vbox   quantile LightGBM on the VentBox emission index (theta from results/tune)
  qrf    quantile regression forest on log PM2.5 (YK074)
  l2     LightGBM with squared error on PM2.5 (point baseline)
Meteorology of D+1..D+h: ERA5 ('pp') in every year; archived ECMWF IFS forecasts ('nwp') for target days from
2024-03-15, applied to the same fitted models (perfect-prognosis training).
Saved per learner: issue and target dates, year, mode, observed PM2.5, sorted learner-space quantiles and the
V, G of D+h needed to map them back to concentrations.

Usage: python -I src/exp_main.py <target level|diff> <fire 0|1> [theta json path or pattern with {h} or ""] [horizons, e.g. 1 or 1,2,3]
"""
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import lightgbm as lgb  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from quantile_forest import RandomForestQuantileRegressor  # noqa: E402

from common import RESULTS, load_city, load_hourly_matrices, target_mask  # noqa: E402
from experiment import (PARAMS, Theta, assemble, load_fires, load_nwp_fut, target_met,  # noqa: E402
                        transformed_target)

TAUS = np.round(np.arange(1, 20) / 20, 3)
YEARS = list(range(2020, 2027))
SEEDS = (0, 1)
NWP_START = "2024-03-15"


def lgb_quantiles(Xtr, ztr, Xtests, params):
    outs = [np.zeros((len(X), len(TAUS))) for X in Xtests]
    for k, t in enumerate(TAUS):
        for s in SEEDS:
            m = lgb.LGBMRegressor(objective="quantile", alpha=float(t), random_state=s, **params).fit(Xtr, ztr)
            for o, X in zip(outs, Xtests):
                if len(X):
                    o[:, k] += m.predict(X) / len(SEEDS)
    return outs


def lgb_point(Xtr, ytr, Xtests, params):
    outs = [np.zeros(len(X)) for X in Xtests]
    for s in SEEDS:
        m = lgb.LGBMRegressor(objective="regression", random_state=s, **params).fit(Xtr, ytr)
        for o, X in zip(outs, Xtests):
            if len(X):
                o += m.predict(X) / len(SEEDS)
    return outs


def qrf_quantiles(Xtr, ztr, Xtests):
    med = Xtr.median()
    m = RandomForestQuantileRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33, n_jobs=2,
                                      random_state=0).fit(Xtr.fillna(med), ztr)
    return [m.predict(X.fillna(med), quantiles=list(TAUS)) if len(X) else np.zeros((0, len(TAUS)))
            for X in Xtests]


def run_horizon(args):
    h, target, use_fire, theta_d = args
    theta = Theta(**theta_d)
    city = load_city()
    mats = load_hourly_matrices()
    fires = load_fires(city.index) if use_fire else None
    fut = load_nwp_fut()
    idx = city.index
    params = dict(PARAMS, n_jobs=2)
    y = city["pm25"].shift(-h)
    Xl_pp = assemble(city, mats, h, None, fires)[0]
    Xl_nwp = assemble(city, mats, h, None, fires, fut=fut)[0]
    Xv_pp, _, _, e = assemble(city, mats, h, theta, fires)
    Xv_nwp = assemble(city, mats, h, theta, fires, fut=fut)[0]
    zl, refl = transformed_target(city, h, None, None, target)
    zv, refv = transformed_target(city, h, theta, e, target)
    Vp, Gp = target_met(city, mats, h, theta)
    Vn, Gn = target_met(city, mats, h, theta, fut=fut)
    tdate = idx + pd.Timedelta(days=h)
    nwp_ok = (tdate >= pd.Timestamp(NWP_START)) & Xl_nwp["f_logVha"].notna().to_numpy() & Vn.notna().to_numpy()
    rows = {k: [] for k in ("log", "vbox", "qrf", "l2")}
    t0 = time.time()
    for Y in YEARS:
        tr = target_mask(idx, h, "2018-01-01", f"{Y - 1}-12-31") & y.notna().to_numpy()
        te = target_mask(idx, h, f"{Y}-01-01", f"{Y}-12-31") & y.notna().to_numpy()
        ten = te & nwp_ok
        sets = [("pp", te)] + ([("nwp", ten)] if ten.any() else [])
        okl = tr & zl.notna().to_numpy()
        okv = tr & zv.notna().to_numpy()
        ql = lgb_quantiles(Xl_pp[okl], zl[okl], [(Xl_pp if m == "pp" else Xl_nwp)[s] for m, s in sets], params)
        qv = lgb_quantiles(Xv_pp[okv], zv[okv], [(Xv_pp if m == "pp" else Xv_nwp)[s] for m, s in sets], params)
        qq = qrf_quantiles(Xl_pp[okl], zl[okl], [(Xl_pp if m == "pp" else Xl_nwp)[s] for m, s in sets])
        pl2 = lgb_point(Xl_pp[tr], y[tr], [(Xl_pp if m == "pp" else Xl_nwp)[s] for m, s in sets], params)
        for j, (mode, s) in enumerate(sets):
            base = pd.DataFrame({"issue": idx[s], "target": tdate[s], "year": Y, "mode": mode, "h": h,
                                 "y": y[s].to_numpy()})
            V = (Vp if mode == "pp" else Vn)[s].to_numpy()
            G = (Gp if mode == "pp" else Gn)[s].to_numpy()
            for name, q, ref in (("log", ql[j], refl), ("qrf", qq[j], refl), ("vbox", qv[j], refv)):
                zq = np.sort(q + ref[s].to_numpy()[:, None], axis=1)
                df = base.copy()
                if name == "vbox":
                    df["V"], df["G"] = V, G
                for k in range(len(TAUS)):
                    df[f"z{k}"] = zq[:, k]
                rows[name].append(df)
            df = base.copy()
            df["point"] = pl2[j]
            rows["l2"].append(df)
        print(f"h={h} Y={Y} train {tr.sum()} test {te.sum()} nwp {ten.sum()} {time.time() - t0:.0f} s", flush=True)
    return h, {k: pd.concat(v, ignore_index=True) for k, v in rows.items()}


def load_thetas(target, use_fire, theta_spec=""):
    """Per-horizon theta: a path pattern with '{h}', a single json path for all horizons, or (default) the CMA-ES
    results results/tune/best_theta_h{h}_<target>_fire<fire>.json, falling back to the default Theta."""
    spec = theta_spec or str(RESULTS / "tune" / f"best_theta_h{{h}}_{target}_fire{int(use_fire)}.json")
    out = {}
    for h in (1, 2, 3):
        f = Path(spec.replace("{h}", str(h)))
        out[h] = json.loads(f.read_text())["theta"] if f.exists() else Theta().__dict__
    return out


def main(target="level", use_fire="1", theta_spec="", horizons="1,2,3"):
    """Run the given horizons (comma-separated); meta.json is merged, so horizons can be run one after another as
    their theta becomes available."""
    hs = [int(v) for v in str(horizons).split(",") if v]
    thetas = load_thetas(target, bool(int(use_fire)), theta_spec)
    out = RESULTS / "main"
    out.mkdir(parents=True, exist_ok=True)
    mpath = out / "meta.json"
    meta = json.loads(mpath.read_text()) if mpath.exists() else {}
    meta.update({"target": target, "fire": int(use_fire), "taus": TAUS.tolist(), "seeds": SEEDS, "params": PARAMS,
                 "nwp_start": NWP_START})
    meta.setdefault("theta", {})
    meta.setdefault("seconds_h", {})
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=min(3, len(hs))) as pool:
        for h, res, secs in pool.map(timed_horizon, [(h, target, bool(int(use_fire)), thetas[h]) for h in hs]):
            for name, df in res.items():
                df.to_parquet(out / f"raw_{name}_h{h}.parquet", index=False)
            # re-read before writing: other horizons may run in parallel processes and write their own entries
            cur = json.loads(mpath.read_text()) if mpath.exists() else {}
            for k in ("theta", "seconds_h"):
                meta[k] = {**cur.get(k, {}), **meta[k]}
            meta["theta"][str(h)] = thetas[h]
            meta["seconds_h"][str(h)] = secs
            mpath.write_text(json.dumps(meta, indent=2))
            print(f"h={h} written, {secs} s", flush=True)
    print("done", round(time.time() - t0), "s", flush=True)


def timed_horizon(args):
    t0 = time.time()
    h, res = run_horizon(args)
    return h, res, round(time.time() - t0)


if __name__ == "__main__":
    main(*sys.argv[1:])
